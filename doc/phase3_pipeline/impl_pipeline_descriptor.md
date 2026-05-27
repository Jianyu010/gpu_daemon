# Phase 3 — PipelineDescriptor Design

## Structure

`StageDirective` carries a per-kernel-class parameter union so that GEMM, norm/softmax,
activation, and communication stages each encode only their relevant parameters without
wasting payload space.

```cpp
// Per-kernel parameter sets (union — pick the branch matching FuncType)
union KernelParams {
    // GEMM family: QKV proj, attention GEMM, out proj, expert FFN up/down
    struct GemmParams {
        uint32_t tile_mb;      // block tile rows
        uint32_t tile_nb;      // block tile cols
        uint32_t tile_kb;      // K-strip per accumulation step
        uint8_t  splitk;       // K split factor (1 = no split)
        uint8_t  thread_tm;    // per-thread micro-tile rows (0 = kernel default)
        uint8_t  thread_tn;    // per-thread micro-tile cols
        uint8_t  _pad;
    } gemm;                    // 16 bytes

    // Norm + Softmax family: RMSNorm, LayerNorm, row-wise Softmax
    struct NormParams {
        uint32_t tile_rows;    // rows per block
        float    scale;        // softmax: 1/sqrt(d); norm: 1.0 typically
    } norm;                    // 8 bytes

    // Elementwise activation family: ReLU, GELU, SiLU, residual add
    struct ActParams {
        uint32_t tile_elems;   // elements per thread-block
    } act;                     // 4 bytes

    // Cross-GPU communication: AllReduce (TP/EP), AllToAll (MoE dispatch/collect)
    // No ring/tree algo fields — collectives are eliminated (see OVERVIEW.md).
    // Workers write output directly to peer HBM via job.output P2P pointer.
    // job.sb points to a ScoreBoard on the destination GPU; arrival counting is
    // handled by the existing scoreboard completion mechanism.
    struct CommParams {
        uint32_t n_peers;           // = n_GPUs for AllReduce; feeds sb.n_jobs_expected
        uint32_t buffer_pool_size;  // allocation hint for ReduceAccumBuffer / ExpertIncomingBuffer
    } comm;                         // 8 bytes
};

struct StageDirective {
    FuncType        func;      // 1 byte
    DirectiveType   tiling;    // 1 byte — Standard2D | SplitK
    StageDependency dep;       // 1 byte — TileLocal | RowStripe | CrossStripe | FullBarrier
    uint8_t         _pad;      // 1 byte
    KernelParams    params;    // 16 bytes (union width = GemmParams)
};                             // total: 20 bytes — fits in 1 cache line per stage

struct PipelineDescriptor {
    uint32_t       n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> version;
    // Per-batch output shapes (rows, cols, tile-grid counts, intermediate buffer offsets)
    // are NOT stored here. The host cannot know token-count-dependent extents at
    // SET_PIPELINE time (e.g., tokens routed to a specific expert vary per batch).
    // Runtime shapes live in ScoreBoard/BatchContext records, filled by JobIssuer
    // and workers as each batch becomes concrete. See G2 in ROADMAP.
};
```

Allocated per-device as a pinned-mapped buffer (`cudaHostAllocMapped`). Each
`DeviceAgent` owns one descriptor. `HostScheduler` fans out `SET_PIPELINE` and
`UPDATE_DIRECTIVE` to all relevant agents. Host writes updates; the device reads its
own descriptor on each batch via seqlock.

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

## Startup Initialization

Long term, daemon startup supports a **null** pipeline state: persistent loops spin, but
no execution starts until both a pipeline definition and data are present. If data
arrives first, it waits behind the token queue until a pipeline is defined. If a pipeline
arrives first, it is stored and waits for data.

For the current pre-Python implementation, `DeviceAgent` installs a compatibility
default pipeline so existing demos and smoke tests can run without an external Python
client. That default should evolve toward a full-layer demo pipeline using dummy inputs
(for example, matrices routed to a specific expert), not a permanent single-op semantic.
A temporary MatrixSum single-stage default may be kept only as a compatibility shim while
the full-layer demo path is being built.

```cpp
PipelineDescriptor* pd = /* cudaHostAlloc */;
if (has_default_demo_pipeline) {
    pd->n_stages = default_demo.n_stages;
    for (uint32_t i = 0; i < default_demo.n_stages; ++i) {
        pd->stages[i] = default_demo.stages[i];
    }
} else {
    pd->n_stages = 0;  // null state: JobIssuer does not issue compute work
}
pd->version.store(0, relaxed);
```

Token-carried `func_type` and `directive_type` remain compatibility/debug fields until
Task 14 decides their cleanup. The descriptor is the source of truth for newly issued
jobs once a non-null pipeline exists.

---

## Multi-Stage Token Flow (D2 — Non-Strict Sequential with Smart Blocking)

For each arriving token batch, `JobIssuer` enqueues **all** jobs for **all** tiles and
**all** stages of that batch before advancing to the next batch. This is the enqueue
ordering guarantee — it does not imply sequential stage execution by workers.

Jobs whose input dependencies are not yet satisfied carry a **blocked** flag in
`JobQueue`. Workers scan the queue, skip blocked entries, and execute any ready job.
Workers naturally operate across batches and stages simultaneously — this is not
coordinated; it is normal asynchronous queue depletion.

**Unblocking taxonomy (from G8 `StageDependency`):**

| `dep` | Output job (r,c) of stage k unblocks when |
|---|---|
| `TileLocal` | input tile (r,c) of stage k-1 is done |
| `RowStripe` | all input tiles in row r of stage k-1 are done |
| `CrossStripe` | input row r of left matrix AND col c of right matrix are done |
| `FullBarrier` | all input tiles of stage k-1 are done |

`ScoreBoardWatcher` updates per-tile completion bits and derived row/column counters in
the expanded `ScoreBoard`. When the condition for a blocked job is met, it clears the
blocked flag. Workers re-encounter the entry on the next scan and execute it.
`JobIssuer` is the sole job creator. `ScoreBoardWatcher` is the sole unblocking agent.
No stage-k job is ever re-issued; it is only unblocked.

**Buffer assignment (set by `JobIssuer` at enqueue time):**
```
Stage 0           : input = TokenInBuffer.matrix (HBM),  output = IntermediateBuffer[0] (HBM)
Stage k (middle)  : input = IntermediateBuffer[k-1],     output = IntermediateBuffer[k]
Stage n-1 (last)  : input = IntermediateBuffer[n-2],     output = TokenOutBuffer.matrix
```
PCIe touches per token: one struct read at stage 0 (`TokenInBuffer` metadata), one
struct write at stage n-1 (`B_READY` in `TokenOutBuffer`). All intermediate traffic is
pure HBM. On final-stage completion, `ScoreBoardWatcher` marks `B_READY` for the host.

---

## Parameter Changes via UPDATE_DIRECTIVE

The host serializes a `HostCommand` with `type=UPDATE_DIRECTIVE` and a payload:

```cpp
struct UpdateDirectivePayload {
    uint32_t      stage_idx;
    DirectiveType tiling;
    StageDependency dep;
    KernelParams  params;   // union; host fills only the branch matching stage func
};
```

`HostCommandDecoder` applies it:
```cpp
pipeline->version.fetch_add(1, acq_rel);  // start write
auto& s = pipeline->stages[payload.stage_idx];
s.tiling  = payload.tiling;
s.dep     = payload.dep;
s.params  = payload.params;
__threadfence_system();
pipeline->version.fetch_add(1, release);  // end write
```

`JobIssuer`'s seqlock read ensures it sees either old or new parameters, never partial.

**Python-side parameter dataclasses:**
```python
@dataclass
class GemmStageParams:
    tile_mb: int = 128; tile_nb: int = 128; tile_kb: int = 16
    splitk: int = 1;    thread_tm: int = 0; thread_tn: int = 0

@dataclass
class NormStageParams:
    tile_rows: int = 32; scale: float = 1.0

@dataclass
class ActStageParams:
    tile_elems: int = 256

@dataclass
class CommStageParams:
    n_peers: int = 8; buffer_pool_size: int = 0
```

Each maps to the corresponding `KernelParams` branch in the payload.

---

## Cross-GPU Job Routing (P2P Output and ScoreBoard)

For pipeline stages that route output to another GPU, `JobIssuer` sets:

```cpp
job.output = peer_hbm_ptr;          // P2P address on target GPU (via NVLink mapping)
job.sb     = peer_sb[target_gpu][sb_idx];  // ScoreBoard on target GPU
```

The worker writes `job.output[...] = result` and calls
`job.sb->n_jobs_finished.fetch_add(1)` — both are transparent NVLink writes.
`ScoreBoardWatcher` on the target GPU sees completion and posts the downstream job.
No communication kernel or `CommTarget` struct is needed; all communication is implicit
in where `output` and `sb` point.

**New `DeviceConfig` field:**
```cpp
ScoreBoard** peer_sb[N_DEVICES];   // like peer_hrq / peer_hgl today
```

**AllReduce accumulation** (multiple GPUs writing to same output region):
ROADMAP D13 resolves this with a `Job.accumulate` flag. Workers use
`atomicAdd(job.output + idx, value)` when `job.accumulate` is set and plain store
otherwise. `FuncType::PartialAdd` is not added; distinct-lane staging plus a local reduce
job is rejected for Phase 3 because it adds a reduce job type and N× staging space.
