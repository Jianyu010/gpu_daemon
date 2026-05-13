# Phase 3 — PipelineDescriptor Design

## Structure

```cpp
struct StageDirective {
    FuncType       func;         // which kernel to run
    DirectiveType  tiling;       // how to tile (Standard2D, SplitK, ...)
    uint32_t       tile_mb;      // M-dimension tile size (rows)
    uint32_t       tile_nb;      // N-dimension tile size (cols)
    uint32_t       tile_kb;      // K-dimension tile size (for SplitK)
};

struct PipelineDescriptor {
    uint32_t       n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> version;
};
```

Allocated as a pinned-mapped buffer (`cudaHostAllocMapped`). All GPUs address the same
physical memory. Host writes updates; GPUs read on each batch via seqlock.

---

## Seqlock Pattern (JobIssuer → PipelineDescriptor)

Version is odd while a write is in progress, even when stable. Readers retry if they
observe an odd version or if version changes between two reads:

**Writer (HostCommandDecoder):**
```cpp
// Step 1: signal write in progress (version → odd)
pipeline->version.fetch_add(1, acq_rel);
// Step 2: write all fields
pipeline->n_stages = ...;
pipeline->stages[i] = ...;
// Step 3: signal write complete (version → even)
__threadfence_system();
pipeline->version.fetch_add(1, release);
```

**Reader (JobIssuer, thread-0):**
```cpp
uint32_t v1, v2;
StageDirective local_stages[MAX_PIPELINE_STAGES];
uint32_t n;
do {
    v1 = pipeline->version.load(acquire);
    if (v1 & 1) { __nanosleep(...); continue; }  // write in progress
    n = pipeline->n_stages;
    for (int i = 0; i < n; i++) local_stages[i] = pipeline->stages[i];
    __threadfence_system();
    v2 = pipeline->version.load(acquire);
} while (v1 != v2);
// local_stages is now a consistent snapshot
```

The seqlock ensures JobIssuer always sees a consistent `PipelineDescriptor` even if
`HostCommandDecoder` updates it mid-read. Retry loops are bounded in practice because
pipeline updates are rare (user-initiated, not per-batch).

---

## Single-Stage Initialization Default

On startup, `DeviceAgent` initializes the descriptor to match current behavior:

```cpp
PipelineDescriptor* pd = /* cudaHostAlloc */;
pd->n_stages = 1;
pd->stages[0] = { FuncType::Gemm, DirectiveType::Standard2D,
                  ROW_DIM_PER_BLOCK, COL_DIM_PER_BLOCK, 0 };
pd->version.store(0, relaxed);
```

Existing tests pass without any host-side `set_pipeline` call.

---

## Multi-Stage Token Flow (Option A — Sequential)

With N stages, JobIssuer issues jobs for all tiles of stage 0. When ScoreBoardWatcher
detects stage 0 complete, it does NOT mark the output as `B_READY` for the host yet —
instead it triggers stage 1 by:

1. Setting the stage-0 output buffer as the stage-1 input buffer.
2. Signaling JobIssuer to begin stage 1 issue (via a shared stage counter or by
   directly calling the issue function from ScoreBoardWatcher).
3. After the final stage N-1 completes, marking the output `B_READY` for the host.

**Buffer management for intermediate stages:**
- Intermediate buffers (stage 0 output = stage 1 input) can reuse the existing
  `TokenOutBuffer` pool for the first stage and a new `IntermediateBuffer` pool for
  subsequent stages. This is the key implementation decision for Phase 3.
- Alternatively: chain `TokenOutBuffer[i]` → `TokenInBuffer[j]` by pointer swap inside
  the ScoreBoardWatcher after stage completion. No new buffer type needed if dims match.

---

## Tiling Parameter Changes via UPDATE_DIRECTIVE

The host serializes a `HostCommand` with `type=UPDATE_DIRECTIVE` and a payload like:

```cpp
struct UpdateDirectivePayload {
    uint32_t stage_idx;
    DirectiveType tiling;
    uint32_t tile_mb, tile_nb, tile_kb;
};
```

`HostCommandDecoder` applies it:
```cpp
pipeline->version.fetch_add(1, acq_rel);  // start write
pipeline->stages[payload.stage_idx].tiling  = payload.tiling;
pipeline->stages[payload.stage_idx].tile_mb = payload.tile_mb;
// ... etc
__threadfence_system();
pipeline->version.fetch_add(1, release);   // end write
```

`JobIssuer`'s seqlock read ensures it either sees the old parameters or the new ones,
never a partial update.
