# Phase 5a · Step 1 — Unified DataBlock pool

**Depends on:** nothing (foundation). **Status:** not started.

## 1. Scope

Collapse `TokenInBuffer` + `TokenOutBuffer` into one **`DataBlock`** type managed as a single pool,
claimed by status, with roles (source/sink) assigned per issue round rather than baked into the
type. Make the claim **CAS** so multiple writers (later: remote senders) are race-free. Add the
fields the rest of 5a needs: the program counter `(class, layer)`, the `expert_id` tag, and the
per-row **back-route map**.

This step is **structures + the fetch/claim mechanism only.** Pipeline/SOP semantics (who sets
`class`, what the transitions are) arrive in Steps 2–3; here `class`/`layer` are inert carried
fields with a trivial default so the *existing* single-op flow keeps working.

### In scope
- `DataBlock` struct (replaces the two buffer structs).
- One pool `DataBlock* pool[]` per device (replaces separate `ti[]` / `to[]` arrays) — or a typed
  view over one arena. **D1.1**: one unified pool vs two logical views; see Open questions.
- `FetchBuffer` → `compare_exchange` claim.
- Role-flip on completion expressed as status transitions over the unified pool.
- Back-route map storage on the block (allocated, not yet populated by Dispatch — Step 6).
- Keep `make tapid-test` / existing single-op e2e green on the new type.

### Out of scope (later steps)
- Meaning of `class`/`layer` transitions (Steps 2–3).
- Remote/peer claim + system-scope fence (Step 5 — but the CAS lands here).
- Dispatch populating the back-route map (Step 6).
- SOP-internal scratch redesign (Step 3 confirms scratch stays in the scoreboard `ibuf`).

## 2. The `DataBlock` type (proposed)

```cpp
enum class BlockClass : uint16_t {   // which SOP applies; default keeps legacy single-op flow
    Legacy = 0,        // current behavior: func_type/directive_type drive a one-stage SOP
    // 5b/5c add: AttnIn, NormRoute, ExpertIngress, CombineIn, ...
};

struct BackRoute {                   // per-row origin, for Combine scatter-home (Step 6)
    uint64_t request_id;
    uint32_t src_device;
    uint32_t src_row;
    uint32_t kv_loc;                 // reserved for decode (Phase 5b+); 0 in prefill
};

struct DataBlock {
    float*   matrix;
    int32_t  epoch_id;
    uint32_t token_row_n;
    uint32_t token_col_n;

    // program counter (Step 2 sets transitions; inert here)
    BlockClass block_class{BlockClass::Legacy};
    uint16_t   layer_idx{0};

    // routing / gather (Step 6 populates; carried here)
    uint32_t expert_id;              // gather key on the receiver
    BackRoute* back_route;           // length token_row_n; nullptr in Legacy
    uint32_t   n_back_route;

    // legacy single-op compatibility (drives BlockClass::Legacy SOP until Step 3)
    FuncType      func_type{FuncType::MatrixSum};
    DirectiveType directive_type{DirectiveType::Standard2D};
    uint64_t request_id{0};          // legacy correlation key (subsumed by back_route later)

    cuda::atomic<BufferStatus, cuda::thread_scope_system> status{B_STALED};
};
```

`ScoreBoard.input` / `.output` become `DataBlock*` (was `TokenInBuffer*` / `TokenOutBuffer*`).

## 3. CAS claim

`FetchBuffer` today is load-then-store ([scheduler_daemons.cu:57-58](../../../src/scheduler_daemons.cu)):
safe only because each pool has a single writer per state. The unified pool + future remote senders
need a real CAS:

```cpp
template <typename T>
__device__ T* FetchBuffer(T* pool[], size_t n, BufferStatus want, BufferStatus set, uint32_t* cursor) {
    uint32_t i = cursor ? *cursor : 0;
    while (ShouldRun()) {
        BufferStatus expected = want;
        if (pool[i]->status.compare_exchange_strong(
                expected, set, cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            if (cursor) *cursor = (i + 1) % n;
            return pool[i];
        }
        i = (i + 1) % n;
    }
    return nullptr;
}
```

Single-writer call sites behave identically (CAS succeeds first try). Multi-writer correctness is
what Step 5 relies on.

## 4. Role-flip = status transitions over one pool

A round (unchanged control flow in JobIssuer/SBW):
1. JobIssuer claims a **source**: CAS `B_READY → B_INUSE`.
2. JobIssuer claims a **sink**: CAS `B_CLEANED → B_FILLING`.
3. Workers fill the sink.
4. SBW on batch-complete: sink `B_FILLING → B_READY` (already at [scheduler_daemons.cu:651](../../../src/scheduler_daemons.cu)),
   then source `B_INUSE → … → B_CLEANED` (BufferCleaner path, [:655-658](../../../src/scheduler_daemons.cu)).
5. The sink (now `B_READY`) is the next round's source. Ping-pong over one pool.

No In/Out partitioning of HBM. The external-vs-local *filler* (host feeder vs local workers) is a
role, not a type.

## 5. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | replace `TokenInBuffer`/`TokenOutBuffer` with `DataBlock`; add `BlockClass`, `BackRoute`; `ScoreBoard.input/output` → `DataBlock*` |
| `include/scheduler_daemons.cuh` | `FetchBuffer` signature stays; impl → CAS |
| `src/scheduler_daemons.cu` | `FetchBuffer` CAS; `JobIssuer`/`SBW` use `DataBlock`; `InitOutBuffer`/`InitScoreboard` field names |
| `src/io_interface.cu` | host feeder writes `DataBlock` fields (`MonitorAndMoveData*`, `DataFeeder`) |
| `src/auxiliary.cu` | status-string helpers unchanged; any `TokenInBuffer` refs |
| `tests/*` | rename in the existing tapid e2e harness; add the Step-1 unit test below |

`d_config` (device config) `ti[]`/`to[]` arrays → `pool[]` (or two views — **D1.1**).

## 6. Test gate

Green = all of:
1. **CAS race test** — N device threads hammer `FetchBuffer` on a pool with M < N free blocks;
   exactly M succeed, no block double-claimed, no torn status. (standalone, no daemon)
2. **Ping-pong test** — drive K rounds where each round's sink becomes the next source over one
   pool of size P < K; data integrity preserved across rounds.
3. **Regression** — the existing single-op tapid e2e (`make tapid-test`) passes unchanged on
   `DataBlock` with `BlockClass::Legacy`.

New target: `make datablock-test ARCH=sm_89 && ./build/datablock_test` → PASS.

## 7. Open questions

- **D1.1 — one pool vs two views.** Single `pool[]` claimed purely by status (cleanest, max HBM
  flexibility) vs two logical views (`in-ish`/`out-ish`) over one arena to ease the host-feeder
  transition. *Lean: one pool; host feeder just CAS-claims a `B_CLEANED` block like any producer.*
- **D1.2 — back_route allocation.** Inline fixed-max array on the block (simple, wastes HBM at
  large `token_row_n`) vs a side arena pointer (flexible, one more allocation). *Lean: side arena
  pointer; `nullptr` in Legacy.*
- **D1.3 — `BlockClass` width / namespace.** Keep as a small enum extended per sub-phase, or a
  registered id (parallels the SOP registry in Step 3). *Defer to Step 3; `uint16_t` reserves room.*
- **D1.4 — status enum additions.** Does remote claim need a distinct `B_REMOTE_FILLING` to keep
  local cleaners from touching in-flight remote sinks? *Revisit in Step 5; not needed for Step 1.*
