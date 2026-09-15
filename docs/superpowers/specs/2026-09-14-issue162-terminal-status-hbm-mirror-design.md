# Issue 162 — Terminal DataBlock status: HBM device-side mirror (design)

**Status:** design (derived from GitHub issue #162), **not yet implemented**
**Baseline:** `15f5f92` (issue #161 landed: `ShouldRun()` reads an HBM stop word, worker idle sleep removed, frontier race fixed)
**Precondition:** issue #161 is merged. Its DMA-to-device-mirror mechanism (`cudaMemcpyAsync` on a dedicated non-blocking stream + pinned staging) is the proven template reused here.

---

## 1. Problem

Terminal `DataBlock` descriptors (`term_in` / `term_out`) live in host-mapped
pinned memory (`cudaHostAllocMapped`, `src/device_agent.cu:698`, `:723`), and
`DataBlock::status` is a `cuda::atomic<BufferStatus, cuda::thread_scope_system>`
(`include/buffer_types.cuh:778`). Device poll loops read those status words on the
hot path. `N_TERMINAL = N_TOKEN_BUFFER = 15` (`include/config.cuh:91`, `:111`).

`hbm_poll_bench` S7 (results doc `2026-09-13-hbm-poll-contention-results.md`) shows:

| what 80 poller CTAs do (thread 0) | HBM compute | probe (JobIssuer-shaped) | host H2D |
|---|---:|---:|---:|
| acquire an HBM `thread_scope_device` word | 100.0% | 99.9–100.0% | 100.0% |
| acquire an HBM `thread_scope_system` word | 100.0% | 99.9–100.0% | 100.0% |
| acquire a **host-mapped** `thread_scope_system` word (spin) | 34.65% | 2.49% | 17.48% |
| acquire a **host-mapped** `thread_scope_system` word (1 ms) | 94.01% | 89.50% | 93.35% |

- A single host-mapped system acquire is ~2.7 µs; the same loop on HBM is ~234 ns (~11×).
- **Scope is not the problem, location is**: HBM `thread_scope_system` is free.

### Device poll sites that load host-mapped terminal status

| site | loop shape | today |
|---|---|---|
| `FetchHighestPcReady`, `src/scheduler_daemons.cu:973–1015` (Mode T source claim) | `while (ShouldRun())`: load **every** `term_in` status (`:984`) and every work-pool status (`:996`), `__nanosleep(64)` | `source_poll` was 94.6% of wall at 4 tokens in the post-#150 profile; **15 host-mapped system acquires per iteration** |
| `ClaimPipelineSource` legacy path, `:1142–1170` | scan `term_in` with `SubstrateTryClaimStatus`, `__nanosleep(64)` | 15 host-mapped acquires/iteration |
| `ClaimPipelineSourceTraced`, Mode L `MODE_L_AWAIT_TERMINAL`, `:1093` | poll the traced terminal sink until it leaves `B_FILLING`, `__nanosleep(64)` | 1 host-mapped acquire/iteration for the whole last node |
| `FetchBuffer` for the terminal sink, `:162`/`:1566` | spin until a `term_out` is `B_CLEANED` (host MoveOut released one) | host-mapped acquires until the host catches up |
| `HotSpotIdentifier`, `src/coordinate_daemons.cu:303` | every CoordRequester round, load every `term_in` status | 15 host-mapped acquires/round |

Constraint #88: on x86 `cudaDevAttrHostNativeAtomicSupported == 0`, so device-side
atomic **RMW** (CAS / `fetch_*`) on host-mapped memory faults. Terminal claims stay
load + store with JobIssuer as the sole device claimant; work-pool (HBM) descriptors
retain CAS.

---

## 2. Decision: HBM per-slot mirror, **no generation word**

The issue's design sketch lists two layers: *"HBM per-slot mirror words,
`term_in_hint[i]` and `term_out_hint[i]`"* and *"**also possibly** one per-device
generation word that any host transition bumps, so JobIssuer can poll a single word
and rescan only when it changes."*

**This design takes the mirror and drops the generation word.** Rationale:

1. **HBM polling is free** (S7: 100% compute even with 80 poller CTAs; the entire
   measured damage was host-mapped-specific). JobIssuer is one CTA; 15 HBM words per
   64 ns iteration is far inside the free region. The generation word's "1 load vs 15
   loads" saving is an optimisation that costs almost nothing to skip.
2. **The cache already provides "read from HBM only when it changed."** The 15 mirror
   words (~60 B) stay resident in L1/L2. Unchanged → L1 hits (~30 cycles, no HBM
   traffic). Changed → the writer (device store or host DMA, both coherent through L2)
   invalidates the line → the next load misses and fetches the fresh value from HBM.
   The explicit generation gate is redundant with the coherence protocol.
3. **Dropping the gate removes the ordering hazard.** The issue's *"Visibility of a
   DMA-written word to device acquire loads must be verified, not assumed"* applies to
   the gate: a device that sees `gen` bumped but the mirror/authoritative store not yet
   visible could park on a stale view until the next bump (a lost-wake-up hang). With
   continuous mirror polling there is no gate to mis-order: a stale mirror read simply
   does nothing this iteration and re-reads next iteration. The poll loop itself is the
   liveness mechanism, exactly as today's direct authoritative polling is — the only
   change is that the polled word lives in HBM.

**Net design:** one HBM device-side copy per terminal slot, polled every iteration;
the authoritative host-mapped word is touched **only at claim time**. This is the
issue's own *Ask* verbatim: *"give the device an HBM, device-scope mirror of terminal
status, so that device loops poll HBM and only touch the host-mapped status word on an
actual transition."*

---

## 3. Added data structures

One per device (each device owns its own terminal pools):

```cpp
// HBM, device-scope. Mirror of each slot's authoritative BufferStatus (uint32).
cuda::atomic<uint32_t, cuda::thread_scope_device> term_in_hint[N_TERMINAL];   // == N_TOKEN_BUFFER = 15
cuda::atomic<uint32_t, cuda::thread_scope_device> term_out_hint[N_TERMINAL];
```

| piece | detail |
|---|---|
| allocation | `cudaMalloc` in `DeviceAgent::DeviceMemAlloc`, next to `d_term_in_arena_` / `d_term_out_arena_` (`src/device_agent.cu:692–744`). Zero-init before any kernel runs (same pattern as the HBM stop word at `:682–689`). Initial value must match the corresponding authoritative status after its own `memset` — a mismatch is self-healing anyway (§5). |
| deallocation | `cudaFree` in the `DeviceAgent` teardown, alongside `d_stop_word_` (`:199–205`). |
| `DeviceConfig` | add `DataBlock`-independent fields next to `term_in`/`term_out` (`include/device_config.cuh:118–124`): `cuda::atomic<uint32_t, cuda::thread_scope_device>* term_in_hint;` and `...* term_out_hint;` — raw pointers to the two arrays. Wired in `host_scheduler.cu:327` the same way `cfg.stop_word` is. |
| host side | `DeviceAgent` members: the two device pointers `d_term_in_hint_` / `d_term_out_hint_`, a pinned staging array (below), and a non-blocking mirror stream. |

**Host DMA staging.** The host needs pinned staging the async copy can read. A
single 4-byte staging slot would race if two copies were in flight for the same slot;
use a small pinned array, e.g. `uint32_t h_term_hint_stage_[2][N_TERMINAL]`
(double-buffered) or per-pool arrays. **Overwrite of staging before a copy executes is
harmless**: the mirror is a snapshot, and the device polls it every iteration, so the
last DMA's value is what matters. An intermediate mirror value lost to a staged-over
copy only delays a claim by one poll — a stale-positive, re-verified at claim time.

**Mirror stream.** A dedicated `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`
(`terminal_mirror_stream_`), created with the same rationale as `stop_stream_`
(`src/device_agent.cu:235–248`): the default stream waits behind the resident
`omni_entry`. Reusing `stop_stream_` is acceptable (it is used once, at shutdown) but a
dedicated stream avoids coupling steady-state mirror writes with the shutdown write.

---

## 4. Write protocol (who writes which copy)

**Rule:** every write to a `POOL_TERMINAL` authoritative `status` is paired with a
write to the slot's mirror. Device writes the mirror directly (HBM store, RMW legal);
host writes it via `cudaMemcpyAsync` (4 bytes) on the mirror stream.

**Ordering (issue's rule):** *the authoritative word first, then the mirror, so the
mirror never runs ahead of what the host can see.* Enqueue the DMA immediately after
the authoritative store. The mirror lagging the authoritative word is always safe (a
stale mirror defers a claim; the claim re-verifies).

### Transition matrix

| transition | writer | authoritative | mirror | site |
|---|---|---|---|---|
| `term_in` `B_CLEANED→B_FILLING` | host MoveIn | CAS (`io_interface.cu:185`) | host DMA | MoveIn |
| `term_in` `B_FILLING→B_READY` | host MoveIn | `store(release)` (`:243`) | host DMA | MoveIn |
| `term_in` `B_FILLING→B_CLEANED` (H2D copy failed) | host MoveIn | `SubstrateReleaseToCleaned` (`:200`,`:237`) | host DMA | MoveIn |
| `term_in` `B_READY→B_INUSE` | device JobIssuer | load+store (`SubstrateTryClaimStatus`) | device store | claim primitive |
| `term_in` `B_INUSE→B_CLEANED` | device CleanupTail | `SubstrateReleaseToCleaned` (`:3612`,`:3620`) | device store | release primitive |
| `term_in` → `B_ERROR` | device JobIssuer | `status.store(B_ERROR)` (`:2140`,`:2155`,`:2576`,`:2677`; also `:1040`,`:1044` on the source path) | device store | direct sites |
| `term_out` `B_CLEANED→B_FILLING` | device JobIssuer sink | load+store (`FetchBuffer` → `SubstrateTryClaimStatus`, `:1566`) | device store | claim primitive |
| `term_out` `B_FILLING→B_READY` | device CleanupTail | `store(release)` + existing fences (`:3616`,`:3649`,`:3714–3723`) | device store | publish site |
| `term_out` `B_READY→B_INUSE` | host MoveOut | load+store (`io_interface.cu:267–268`) | host DMA | MoveOut |
| `term_out` `B_INUSE→B_CLEANED` | host MoveOut | `SubstrateReleaseToCleaned` (`:328`) | host DMA | MoveOut |

### Seam points (implementation chokes)

The few primitives that most terminal writes funnel through get the mirror write
added once:

1. **`SubstrateTryClaimStatus`** (`include/data_substrate.cuh:117–135`) — device-only
   terminal claim (load+store). On a successful `POOL_TERMINAL` claim, store the new
   status to the mirror (relaxed; the claim's release store on the authoritative word
   already carries the ordering). Covers `FetchBuffer` sink claims, `TryClaimReadyBlock`
   (`:357`), and the legacy scans.
2. **`SubstrateReleaseToCleaned`** (`include/data_substrate.cuh:109–115`) —
   `__host__ __device__`. Add a device-side mirror store under `__CUDA_ARCH__`; host
   callers (MoveIn failure, MoveOut release) issue the DMA at their call site. Covers
   CleanupTail's releases and both host releases.
3. **Direct `status.store` sites on terminal blocks** — the CleanupTail `B_READY`
   publish, the `B_ERROR` stores, and the JobIssuer input/sink stores at
   `:1773–1811`, `:2140–2310` — pair each with a mirror store (device) or DMA (host).
   A follow-up grep-time invariant (`POOL_TERMINAL` store ⇒ mirror write) is listed
   under verification.

The host call sites that must add a mirror DMA: MoveIn `B_CLEANED→B_FILLING`,
`B_FILLING→B_READY`, and its failure-release (`src/io_interface.cu:185`,`:243`,`:200`,
`:237`); MoveOut `B_READY→B_INUSE` and its release (`:268`, `:328`). These all run in
`DeviceAgent` host threads, so `BumpTerminalMirror(slot, value)` (write staging, enqueue
DMA on `terminal_mirror_stream_`) is directly reachable.

**Relaxed mirror loads/stores.** The mirror is a hint; correctness is decided by the
authoritative claim (which uses acquire/release exactly as today). Mirror accesses can
be `memory_order_relaxed` on both sides.

---

## 5. Read protocol (device poll loops)

The mirror replaces the host-mapped load in each poll loop. On finding an actionable
mirror value, the device does the **authoritative** claim (load+store) — the only
host-mapped touch. Stale-positive mirror (says ready, authoritative already moved) fails
the authoritative claim cleanly and is skipped. Stale-negative (mirror lags a fresh
authoritative value) defers action one iteration; continuous polling heals it. **No
hang mode exists.**

| site | change |
|---|---|
| `FetchHighestPcReady` `:973–1015` | `pool_a` (`term_in`) scan reads `term_in_hint[i]` (relaxed) instead of `term_in[i]->status.load(acquire)`; keep the `B_READY` and `pc` checks, keep the `pool_b` (HBM work-pool) scan as-is, keep the `FetchCandidateReady` / `TryClaimReadyBlock` claim path untouched. |
| `ClaimPipelineSource` legacy `:1142–1170` | mirror-gate the scan: read `term_in_hint`; only attempt the authoritative `SubstrateTryClaimStatus` on `B_READY` mirrors. |
| Mode L `MODE_L_AWAIT_TERMINAL` `:1093` | read the traced slot's mirror instead of its authoritative word; on `!= B_FILLING` proceed to the authoritative path as today. |
| `FetchBuffer(term_out, B_CLEANED, ...)` `:150–172` / `:1566` | terminal-mode (`POOL_TERMINAL`) scan reads `term_out_hint`; attempt the authoritative claim only on `B_CLEANED` mirrors. Work-pool mode unchanged (HBM, CAS). |
| `HotSpotIdentifier` `:303` | read `term_in_hint` instead of authoritative. Since device claims also write the mirror (§4), the mirror reflects device-driven transitions too — no staleness regression. |

No device loop loads a host-mapped terminal status in its poll body any more.

---

## 6. Sleep changes

**Structurally: none.** The loop cadence (`__nanosleep(nanosleep_poll_delay_ns)` = 64 ns
at `FetchHighestPcReady`, the Mode L await and legacy scan; `FetchBuffer` already spins
with no sleep; host MoveIn/MoveOut keep `HOST_MONITOR_SLEEP_MS`) stays byte-for-byte
unchanged.

What changes is the **cost of the body between sleeps**: 15 host-mapped system acquires
(~2.7 µs each, dragging the whole device) become 15 L1-resident HBM hits (~30 cycles
each, free per S7). The existing #134 backoff (64 ns base → 1 ms saturating ceiling) was
invented because idle polls were expensive; that rationale weakens, but the backoff is
harmless now that the poll is free, and keeping it makes the A/B an apples-to-apples
comparison of this change alone.

**Follow-up (out of scope here):** with the mirror in place, the JobIssuer idle sleep
becomes as free as the worker sweep was after #161, so the worker precedent (no idle
sleep) can be revisited for the daemons after the A/B confirms the win.

---

## 7. Edge cases

- **H2D copy failure** (`B_FILLING→B_CLEANED` on the host): covered by the MoveIn
  failure path's mirror DMA (§4).
- **`B_ERROR` output cleanup**: every `POOL_TERMINAL` `B_ERROR` store is paired with a
  mirror store (§4 seam #3); a device loop that must not claim an errored slot sees it
  on the mirror.
- **Retained combine-window sink (#34)**, which never publishes: its authoritative
  status is written through the same seams, so its mirror tracks it; a device poll that
  is not supposed to act on it does not (the claim path decides), consistent with today.
- **recv-ring / remote `B_READY` flips** (work pool, HBM): `POOL_WORK`, already HBM and
  CAS — **no mirror**, untouched.
- **Multi-device traced return** (Mode L `MODE_L_AWAIT_RETURN`, `:1101–1113`): scans
  work-pool reception blocks (HBM) — untouched.
- **`set_program` quiesce**: mirrors are HBM, zeroed at allocation, ignored on
  teardown; no interaction with program install.
- **Multiple host transitions in one sweep**: MoveIn filling several slots issues
  several 4-byte DMAs on the mirror stream; they serialize on the stream and the device
  converges on the last value per slot. Intermediate loss is harmless (§3).
- **Staging overwrite before an async copy executes**: harmless (§3).

---

## 8. Multi-GPU / P2P

Mirrors are **per-device** and never touched by a peer (a peer's terminal status is a
local host handshake, not a P2P target). Peer-visible terminal-like state rides
work-pool reception blocks (HBM), which already use system-scope CAS over NVLink and are
out of scope. No P2P or `thread_scope_system` change is needed anywhere in this design.

---

## 9. Host-side DMA mechanism (detail)

Per host terminal transition, after the authoritative store:

```cpp
h_term_hint_stage_[buf][slot] = (uint32_t)new_status;         // pinned staging (host)
cudaMemcpyAsync(d_term_out_hint_ + slot,                      // dst: HBM mirror word
                &h_term_hint_stage_[buf][slot],               // src: pinned staging
                sizeof(uint32_t), cudaMemcpyHostToDevice, terminal_mirror_stream_);
```

(Exactly the `#161` pattern for the stop word: HBM word written by DMA on a
non-blocking stream so it does not queue behind the resident `omni_entry`.) The host
does **not** synchronize per transition — the stream orders the copies; a final
`cudaStreamSynchronize(terminal_mirror_stream_)` at shutdown drains any stragglers.
Device `acquire` loads of the HBM word after a DMA write are the mechanism #161 already
validates; no new assumption is introduced because **no gate exists** — the mirror is
polled continuously, so a not-yet-visible DMA is a stale-positive, not a lost wake-up.

---

## 10. Verification plan (from the issue)

1. **Correctness gates:** `scripts/run_gates.sh`; `wheel` and `movement`
   (multi-device, recv rings, Mode L/P, per-seq ReadyEmit); `pipeline` and `sop`;
   Qwen3.6-27B real-weight prefill at 4 / 64 / 1024 tokens with **bit-identical
   `rel_rms`**; IPC `tapid start` submit/fetch; launch/shutdown stress (`wheel` ×16); a
   multi-request run so terminal slots rotate through `B_CLEANED → … → B_CLEANED` many
   times (this is the case that would catch a lost-wake-up).
2. **Mirror-pairing invariant:** a grep/static check that every `POOL_TERMINAL`
   `status` write is accompanied by a mirror write, so a future terminal store cannot
   silently skip the mirror.
3. **A/B:** `base` (`15f5f92`) vs `mirror`, same build recipe, one `gpu run`, arms
   interleaved with order rotated, ≥3 rounds; report median prefill wall in Mode T and
   Mode L; from a profile build, JobIssuer `source_poll`, body CTA-s, and UCC.

---

## 11. Out of scope / follow-ups

- **Generation word:** rejected (§2); revisit only if a profile shows the 15-word
  mirror poll is measurably hot (S7 says it is not).
- **JobIssuer / daemon idle-sleep removal** (§6): follow-up after the A/B.
- **Per-pool hint granularity / combining mirror writes** across a MoveIn sweep: optional
  micro-optimisation, not needed for the win.
- `stop_flag` is **already solved by #161**: `ShouldRun()` reads the HBM `stop_word`; the
  host-mapped `stop_flag` survives only as the host-visible channel read by **host**
  threads (MoveOut / ActionMonitor), which is not a device hot-path read. The remaining
  host-mapped device reads — `HostCommandQueue`, `HostActionQueue`/`HostSignalCell`,
  `HostDrainSignal`, `BatchContext`, `PipelineDescriptor` seqlock — are out of scope here
  and tracked separately in the issue's related-structures inventory.
