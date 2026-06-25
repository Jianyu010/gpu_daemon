# Phase 5a · Step 7 — Channel (worker-direct-write comms)

**Depends on:** Steps 1 (CAS claim, DataBlock), 4 (worker output ptr via `TileCtx`). **Status:** not started.

## 1. Scope

Generalize the host↔device pipeline into one **Channel**: producer fills a region + flips status;
consumer CAS-claims it. Implement **device↔device** transfer as **worker-direct-write** — a worker
writes its output tile straight into a peer-mapped DataBlock, saving the local-HBM round trip; the
existing SBW completion→`B_READY` flip targets the **remote** status word. No new data daemon; the
status flip is SBW's existing job, just a remote pointer.

> **Abstraction note (light — settle at this step).** Step 7 is **capability-completion, not a new
> layer.** The remote-dst *contract* — SOP declares `out_mode = WriteRemote`, the PersistentCore wrapper
> decodes it, consults the routing map, the substrate resolver returns the address — already lives in
> **Step 4** (`WriteRemote` mode label + writer) and **Step 1** (`BlockRef.device_id` + `ResolveBlockMatrix`).
> Step 7 only *activates the remote branch*: peer address map, the system-scope completion fence (the one
> correctness change), `enablePeerAccess` + probe, and the no-P2P fallback.
>
> **Intra-node vs inter-node seam.** 5a Step 7 implements only the **intra-node P2P branch** (single
> node, NVLink) of the Step-4 `WriteRemote` transport port. The `device_id → transport` choice stays
> **behind the resolver/wrapper** so SOPs and WorkerOp bodies never branch on it; **inter-node**
> direct-write (RDMA/network/UB, phase 6 distributed, not 5a) is an additional resolver branch behind
> the same port, touching zero SOPs and zero kernels. Step 7 is therefore thin enablement for one
> transport branch, not the owner of the remote-write contract.

### In scope
- **Peer address map**: `expert/dest → (device, DataBlock base ptr)`, device-resident, P2P-mapped.
- JobIssuer (issue-side) **claims one remote ingress block per used destination device** via CAS before
  issuing the group; unused destinations carry an explicit null/unused output ref rather than an empty
  scoreboard.
- `BuildTileCtx`/the Step-4 writer resolves the job's output ref to the peer base + tile offset. The
  worker body writes through `ctx.out()`; it does not issue atomics or choose transport.
- Worker writes tile to remote HBM (P2P) — body unchanged; only the pointer is remote.
- **System-scope fence** on the completion path: worker `__threadfence_system()` before counting
  itself done; SBW acquire-load; then the remote `B_READY` flip is safe.
- **Peer-owned bump cursors:** `DataBlock.count` remains a device-scope local regroup cursor. Any
  cross-device row-placement cursor introduced by Step 7/8 must be a system-scope atomic, or the plan must
  avoid remote bumping by assigning static offsets before the write.
- `cudaDeviceEnablePeerAccess` at init; capability probe.
- **PCIe / no-P2P fallback**: pairs without peer access stage through the host path (the existing
  `DataFeeder`/`MonitorAndMoveData` route) — kept as fallback only.

### Out of scope
- Grouping by expert / windowing (Step 8) — here a single source→dest group is enough to prove the
  Channel.
- Combine scatter-home (Step 8).
- **The local-regroup scatter** (Step 8). Step 7 proves the Channel that dispatch actually uses: a
  whole **reception block** CAS-claimed on the peer, body bulk-writes it directly (no extra copy, no
  per-token remote atomic). The per-row regroup into per-expert slabs is a **local** scatter on the
  receiver (Step 8) — it does not cross the device boundary, so it is out of scope here.

## 2. Why worker-direct-write (recap of the decision)

`sb->output` is already a pointer; SBW already flips `output->status = B_READY` on completion
([scheduler_daemons.cu:651](../../../../src/scheduler_daemons.cu)) and the status atomic is
`thread_scope_system` (cross-device visible). So:
- Point the output at peer HBM → workers write direct (saves write-local + read-local-by-sender).
- SBW's same one-line flip lands on the remote block. **No worker-to-worker coordination, no Sender
  daemon for data.** Division: JobIssuer **claims** (issue-side CAS) → worker **writes** → SBW
  **flips** (unchanged).

The one real correctness change: completion ordering must be **system-scope** (today it's
device-scope, e.g. `MarkJobFinished`). A worker's remote writes must be globally visible before SBW
flips `B_READY`.

`DataBlock.count` is intentionally not that remote correctness primitive: it is a local, device-scope
fill/regroup cursor. Cross-device placement either pre-assigns offsets or uses a separate system-scope
cursor owned by the channel/dispatch path.

## 2b. Structures — peer map + P2P probe (reviewer gap)

Reuses the existing `peer_*` pattern in `DeviceConfig`
([device_config.cuh:44](../../../../include/device_config.cuh) `peer_sb[N_DEVICES]`). Two pieces:

```cpp
// in DeviceConfig:
DataBlock** peer_pool[N_DEVICES];        // device d -> its DataBlock pointer array (P2P-mapped)
size_t      peer_pool_size[N_DEVICES];
bool        peer_access[N_DEVICES][N_DEVICES];   // probe result; [src][dst] true = direct P2P ok
```

**Dest resolution = two existing lookups, no new routing table.** `expert_id → owner device` comes
from the existing `ExpertRouterMap` ([buffer_types.cuh:311](../../../../include/buffer_types.cuh)
`expert_to_devices`); `device → its DataBlock pool base` is `peer_pool[device]`. The claimer CAS-claims
a free block in that peer pool (Step-1 CAS over a P2P-mapped pointer) and gets a stable base
(Step-1 §3 guarantees stable bases).

**Dst kind = `DEVICE_HBM | HOST_DRAM` (D3 — max-flexibility output target).** `WriteRemote` resolves a
*device-visible pointer*; whether it points at peer HBM or **pinned+mapped host DRAM** is invisible to
the store — the table entry carries a `kind`. Host dst requires `cudaHostAlloc(...Mapped)` +
`cudaHostGetDevicePointer` (the device-ptr placed in the table; this is the device-provides-host-ptr
path). Same `__threadfence_system()` + status flip. Caveats: (1) device→host (PCIe) bandwidth ≪ NVLink
→ **host dst = flexibility/fallback**, not the perf path; (2) system-scope `atomicAdd` to host DRAM is
**unreliable over PCIe** → a host dst uses a **static pre-assigned offset**, never the Step-8 bump
allocator. So the write path is identical; only the table entry and the slot-allocation rule differ.

**Probe + fallback decision (reviewer gap).** At init, for every pair call
`cudaDeviceCanAccessPeer`; on success `cudaDeviceEnablePeerAccess`, set `peer_access[s][d]=true`;
on failure leave `false`. **At issue time** the planner reads `peer_access[self][dst]`: `true` →
worker-direct-write; `false` → route that group via the host-staged fallback (existing
`DataFeeder`/`MonitorAndMoveData`). So the per-pair path choice is a single `peer_access[][]` read,
not a runtime guess.

## 3. Required changes

| Change | Where | Note |
|--------|-------|------|
| Peer address map + P2P enable | init / `d_config` | `cudaDeviceEnablePeerAccess`; map `dest → peer DataBlock base` |
| Remote claim at issue | `JobIssuer` | CAS one peer `B_CLEANED→B_FILLING` block per used destination device (needs Step-1 CAS); unused destinations get explicit null/unused refs; backpressure on fail |
| Remote output ptr | `BuildTileCtx` / Step-4 writer | resolve output ref to transport branch + base + offset; worker body only sees `ctx.out()` |
| System-scope fence | worker completion (`workers.cu` `MarkJobFinished` path) | `__threadfence_system()` before done-count; SBW acquire |
| Remote flip | `ScoreBoardWatcher` | same flip for each used remote block after its expected jobs finish; null/unused refs are skipped |
| PCIe fallback | host path | route via existing feeder when no peer access |

## 4. Test gate

- **2-device deposit** — GPU A's workers direct-write a block into GPU B's pool; system-scope fence;
  SBW flips B's block `B_READY`; B's consumer reads **correct bytes** (compare to a local-compute
  reference). Requires ≥2 GPUs on the node.
- **CAS exclusivity** — two source contexts race to claim the same peer block; exactly one wins;
  no double-write.
- **Fence correctness** — stress with many tiles; consumer never observes a pre-fence (stale) value
  after `B_READY` (loop the test to expose ordering bugs).
- **Fallback** — simulate no-P2P; transfer completes via host path; same bytes.

`make channel-test ARCH=sm_89` (multi-GPU) → PASS.

## 5. Open questions

- **D7.1 — claim-vs-issue coupling.** JobIssuer stalls a group if no remote block free. Mitigate by
  issuing local groups first / round-robin (Step 1 cursor). Confirm no deadlock when all peers
  saturated. *Lean: defer-and-retry; never block the issuer hard.*
- **D7.2 — distinct remote-fill status?** Add `B_REMOTE_FILLING` so local cleaners never touch an
  in-flight remote sink (D1.4). *Lean: yes if the local cleaner could otherwise race; decide with
  the 2-device test.*
- **D7.3 — fence granularity.** Per-tile `__threadfence_system()` vs once per job at completion.
  *Lean: once at completion (before done-count), not per-tile store — measure.*
- **D7.4 — address-map vs EPLB.** Map updates must be atomic w.r.t. `router_map` flips
  (coord `SwapStateActivator`). *Wire the read-side here; coordinated updates land with Step 8/EPLB.*
