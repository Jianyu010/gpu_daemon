# Phase 3 — Pipeline Representation & HostCommandDecoder

## Goal

Make the pipeline shape (which kernels run, in which order, with what tiling parameters)
a runtime-configurable property that the host can update without recompiling. Introduce a
`PipelineDescriptor` pinned-mapped buffer and a `HostCommandDecoder` daemon block that
applies host-written commands atomically on-device.

## Status: NOT STARTED

---

## What This Phase Unlocks

Before Phase 3:
- Pipeline = one hardcoded stage (the single `FuncType` carried on the token)
- Changing the kernel requires changing host code that sets `TokenInBuffer.func_type`

After Phase 3:
- `rt.set_pipeline("attn", [Gemm, LayerNorm, Softmax])` writes a `HostCommand`
- `HostCommandDecoder` picks it up on-device, updates `PipelineDescriptor` atomically
- `JobIssuer` reads pipeline stages instead of reading `FuncType` directly from the buffer
- No GPU binary change, no restart

---

## Architecture Decision: Stage Chaining

**Must be resolved before implementation begins.**

**Option A — Sequential per token (recommended starting point)**
Token goes through all N stages before the next token enters. Stage k+1's input is
stage k's output. JobIssuer issues stage 0 jobs first; on completion ScoreBoardWatcher
triggers stage 1 issue; etc.

Pros: fits existing scoreboard-per-batch model cleanly.
Cons: no pipeline overlap between tokens.

**Option B — Pipelined stages**
Different tokens are in different stages simultaneously. Stage 0 processes token T while
stage 1 processes token T-1.

Pros: higher throughput.
Cons: requires a DAG of scoreboards, more complex buffer management.

**Decision**: start with Option A. The scoreboard-per-batch model extends naturally.
Pipelining can be added without changing the data structures — only the issue logic.

---

## New Data Structures (add to `buffer_types.cuh`)

```cpp
#define MAX_PIPELINE_STAGES 16
#define CMD_QUEUE_DEPTH     32
#define CMD_PAYLOAD_BYTES   128

struct StageDirective {
    FuncType        func;
    DirectiveType   tiling;
    uint32_t        tile_mb, tile_nb, tile_kb;
};

struct PipelineDescriptor {
    uint32_t       n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> version;
    // JobIssuer reads version before and after reading stages;
    // retries if version changed mid-read (seqlock pattern)
};

struct HostCommand {
    enum Type : uint8_t {
        SET_PIPELINE,
        UPDATE_DIRECTIVE,
        UPDATE_EVENT,       // Phase 4
        REGISTER_EVENT,     // Phase 4
    } type;
    uint8_t  payload[CMD_PAYLOAD_BYTES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready;
    // 0 = empty, 1 = pending, 2 = consumed
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
    // SPSC: host is sole producer, HostCommandDecoder is sole consumer
};
```

---

## New Daemon: HostCommandDecoder (Block 6)

All existing blocks shift up by 1 (workers become Blocks 7+).

Responsibilities:
- Poll `HostCommandQueue` (pinned-mapped, host writes `ready=1`)
- `SET_PIPELINE`: overwrite `PipelineDescriptor.stages[0..n]`, store `n_stages`, bump `version`
- `UPDATE_DIRECTIVE`: patch `stages[stage_idx].tiling` / tile dimensions in-place, bump `version`
- `UPDATE_EVENT`: patch `EventRegistry` entry (Phase 4)
- `REGISTER_EVENT`: append entry to `EventRegistry` (Phase 4)
- After each update: `__threadfence_system()` + mark command `ready=2`

---

## Changes Required

| File | Change |
|------|--------|
| `buffer_types.cuh` | Add `StageDirective`, `PipelineDescriptor`, `HostCommand`, `HostCommandQueue` |
| `device_config.cuh` | Add `pipeline*`, `hcq*` pointers |
| `coordinate_daemons.cu` | Add `HostCommandDecoder` block (new Block 6) |
| `scheduler_daemons.cu` | `JobIssuer`: read `pipeline->stages[stage_idx]` instead of buffer `func_type`; seqlock on version |
| `device_agent.cu` | Allocate pinned `PipelineDescriptor`, `HostCommandQueue`; initialize with sensible defaults |
| `host_scheduler.cu` | Add host command serialization thread; `set_pipeline()` / `update_directive()` entry points |
| Block numbering | N_DAEMON_BLOCKS += 1; PersistentCore offset += 1 |

---

## Open Questions for Implementation

1. **Seqlock or version retry in JobIssuer?** JobIssuer reads up to 16 `StageDirective` entries
   while `HostCommandDecoder` may be writing. Options: (a) seqlock (read version before+after,
   retry on mismatch); (b) double-buffer descriptors (host writes to B while GPU reads from A,
   then atomically swaps). Seqlock is simpler.

2. **Stage 0 only, or full multi-stage?** Start with n_stages=1 and a single-stage JobIssuer
   that reads `pipeline->stages[0].func` instead of `buffer.func_type`. Extend to N stages once
   the seqlock pattern is verified.

3. **Default pipeline?** On startup, `PipelineDescriptor` should default to a single-stage
   Gemm pipeline (matching current behavior) so existing tests pass without host-side changes.
