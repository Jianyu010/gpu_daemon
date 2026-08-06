# Phase 5a · Step 7 — Channel — **DISSOLVED** (relocated 2026-06-26)

**Status: not a standalone build step.** Step 7 was a *realization* (OVERVIEW §6), not a core wheel.
On review (2026-06-26) its contents split cleanly by owner and were relocated; this file is kept as a
**relocation record + reference material** so nothing is lost while the channel work is folded into the
Step-5 PeerWrite/channel revision and the MoE dispatch/combine work moves to 5b.

## Where each piece went

| Old channel content | New home | Owner | Notes |
|---|---|---|---|
| **`PeerWrite` substrate primitive** (resolve peer addr → system-scope fenced store → flip remote status) | **Step 5 revision** (authored there) | **Substrate** (§1.1 law: one fn, both planes are *callers*) | Additive — composes existing Step-1 peer decode (§3) + CAS + `thread_scope_system` status. **No Step-1–4 struct change.** |
| **System-scope completion fence** on the data path | **Step 5 revision** | Substrate | Step-1 deferred it explicitly ("the CAS lands here; the fence does not"). The one real correctness change. |
| **Peer address map** (`peer_pool[N_DEVICES]`, `peer_access[N][N]`, P2P probe) | **Step 5 revision** | Substrate | Today only legacy phase-4 `peer_sb` exists; this is new. |
| **`CoordTransportService`** managed transport (host-init P2P, RDMA, host-staged) | **Step 5** | Coordination | OVERVIEW §7 already assigns the service to Step 5; this only confirms it. |
| **Data-plane worker-direct-write demo** + 2-device deposit smoke | **5a freeze gate** | — | The minimal end-to-end that proves the 5 contracts compose over the Channel. |
| **MoE Dispatch / Aggregate / Combine** (old dispatch/combine branch) | **5b** | — | Next-round move (LLM-inference component). |

**Ownership law (do not invert).** `PeerWrite` is **substrate-owned** even though it is *authored* during
the Step-5 revision. Coordination and the data-plane worker are **callers**, never re-implementers
(OVERVIEW §1.1, §4 non-goal). Keep both GrantOP output forms alive through the revision:
`DirectWriteIntent` → the **Grant daemon** (`CG_*` lifecycle execution) calls substrate `PeerWrite`
(direct P2P); `TransportAction` → `CoordTransportService` (managed). Losing the direct form loses the
fast path. (The Provider daemon only seeks/claims/posts the grant; all actual movement runs in the Grant
daemon's `CG_*` lifecycle.)

**Step-1 pointer fix (applied 2026-06-29):** `DESIGN_step1_data_substrate.md` now points the remote
claim/fence and D1.4 follow-up at the Step-5 PeerWrite/channel revision. No substrate change.

---

## Reference material — fold into the Step-5 revision

Preserved verbatim-in-substance from the original channel design so the revision has the specifics.

### Scope of the primitive (intra-node P2P branch only)
Generalize host↔device into one **Channel**: producer fills a region + flips status; consumer
CAS-claims it. Device↔device transfer = **worker-direct-write** — a worker writes its output tile
straight into a peer-mapped DataBlock, saving the local-HBM round trip; the existing SBW
completion→`B_READY` flip targets the **remote** status word. No new data daemon. Division of labor:
JobIssuer **claims** (issue-side CAS) → worker **writes** → SBW **flips** (unchanged, just a remote ptr).

5a does only the **intra-node P2P (NVLink) branch**. The `device_id → transport` choice stays **behind
the resolver/wrapper** so SOPs and WorkerOp bodies never branch on it; **inter-node** direct-write
(RDMA/network, phase 6) is an additional resolver branch behind the same port — zero SOPs, zero kernels
touched.

### Structures (peer map + P2P probe)
Reuses the existing `peer_*` pattern in `DeviceConfig` ([device_config.cuh:44](../../../../include/device_config.cuh)).
```cpp
// in DeviceConfig:
DataBlock** peer_pool[N_DEVICES];        // device d -> its DataBlock pointer array (P2P-mapped)
size_t      peer_pool_size[N_DEVICES];
bool        peer_access[N_DEVICES][N_DEVICES];   // probe result; [src][dst] true = direct P2P ok
```
**Dest resolution = two existing lookups, no new routing table.** `expert_id → owner device` from the
existing `ExpertLocationMap` (Step-1 §3f); `device → DataBlock pool base` = `peer_pool[device]`. Claimer
CAS-claims a free block in that peer pool (Step-1 CAS over a P2P-mapped pointer) and gets a stable base
(Step-1 §3 guarantees stable bases).

**Dst kind = `DEVICE_HBM | HOST_DRAM`.** `WriteRemote` resolves a *device-visible pointer*; whether it is
peer HBM or pinned+mapped host DRAM is invisible to the store (table entry carries a `kind`). Host dst:
`cudaHostAlloc(...Mapped)` + `cudaHostGetDevicePointer`. Caveats: (1) device→host PCIe bandwidth ≪ NVLink
→ host dst = flexibility/fallback, not perf; (2) system-scope `atomicAdd` to host DRAM is unreliable over
PCIe → host dst uses a **static pre-assigned offset**, never a bump allocator.

**Probe + fallback.** At init, per pair: `cudaDeviceCanAccessPeer` → on success
`cudaDeviceEnablePeerAccess`, set `peer_access[s][d]=true`; else false. At issue time the planner reads
`peer_access[self][dst]`: true → worker-direct-write; false → host-staged fallback (existing
`DataFeeder`/`MonitorAndMoveData`). Per-pair path choice = a single `peer_access[][]` read.

### The one real correctness change — system-scope ordering
`sb->output` is already a pointer; SBW already flips `output->status = B_READY`
([scheduler_daemons.cu:651](../../../../src/scheduler_daemons.cu)) and that atomic is `thread_scope_system`.
So pointing the output at peer HBM makes workers write direct; SBW's same one-line flip lands on the
remote block. The change: completion ordering must be **system-scope** — a worker's remote writes must be
globally visible before SBW flips `B_READY`. Worker `__threadfence_system()` before counting itself done;
SBW acquire-load; then the remote flip is safe.

`DataBlock.count` is **not** that primitive — it is a local device-scope fill/regroup cursor. Cross-device
placement pre-assigns offsets or uses a separate system-scope cursor owned by the channel/dispatch path.

### Required changes (for the Step-5 revision worklist)
| Change | Where | Note |
|--------|-------|------|
| Peer address map + P2P enable | init / `d_config` | `cudaDeviceEnablePeerAccess`; map `dest → peer DataBlock base` |
| Remote claim at issue | `JobIssuer` | CAS one peer `B_CLEANED→B_FILLING` block per used destination device (Step-1 CAS); unused dests get explicit null/unused refs; backpressure on fail |
| Remote output ptr | `BuildTileCtx` / Step-4 writer | resolve output ref to transport branch + base + offset; worker body only sees `ctx.out()` |
| System-scope fence | worker completion (`workers.cu` `MarkJobFinished` path) | `__threadfence_system()` before done-count; SBW acquire |
| Remote flip | `ScoreBoardWatcher` | same flip for each used remote block after its expected jobs finish; null/unused refs skipped |
| PCIe fallback | host path | route via existing feeder when no peer access |

### Test gate (becomes the 5a freeze-gate smoke)
- **2-device deposit** — GPU A's workers direct-write a block into GPU B's pool; system-scope fence;
  SBW flips B's block `B_READY`; B's consumer reads **correct bytes** vs a local-compute reference. ≥2 GPUs.
- **CAS exclusivity** — two source contexts race for the same peer block; exactly one wins; no double-write.
- **Fence correctness** — stress many tiles; consumer never observes a pre-fence (stale) value after
  `B_READY` (loop to expose ordering bugs).
- **Fallback** — simulate no-P2P; transfer completes via host path; same bytes.

### Open questions carried into the Step-5 revision
- **D7.1 — claim-vs-issue coupling.** JobIssuer stalls a group if no remote block free. Mitigate: issue
  local groups first / round-robin. Confirm no deadlock when all peers saturated. *Lean: defer-and-retry;
  never block the issuer hard.*
- **D7.2 — distinct remote-fill status?** Add `B_REMOTE_FILLING` so local cleaners never touch an
  in-flight remote sink (D1.4). *Lean: yes if the local cleaner could race; decide with the 2-device test.*
- **D7.3 — fence granularity.** Per-tile `__threadfence_system()` vs once per job at completion.
  *Lean: once at completion, not per-tile store — measure.*
- **D7.4 — address-map vs EPLB.** Map updates must be atomic w.r.t. `ExpertLocationMap` epoch flips
  (coord). *Wire the read-side here; coordinated updates land with the 5b EPLB/MoE realization.*
