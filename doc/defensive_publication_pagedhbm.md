# Technical Disclosure: Unified Device-Managed Paged HBM with Driver-Free Cross-Domain Elastic Repartition for Accelerator Inference Runtimes

**Type:** Defensive publication / technical disclosure (NOT a patent application — published to establish prior art and preserve freedom to operate; no exclusive rights claimed)
**Author(s):** Jianyu Long
**Disclosure date:** ____-__-__  *(fill at publication; see timing note below)*
**Suggested venue:** Technical Disclosure Commons (tdcommons.org, free) or IP.com; arXiv acceptable
**License:** Released to the public domain (CC0 1.0) — anyone may use, copy, and implement.

> ⚠️ **Timing — do not publish before checking:** if any of the mechanisms below overlap claims in a
> pending related patent application, lock that application's priority date **first**. Most
> jurisdictions (EP, CN) have no grace period; a pre-filing self-publication destroys foreign rights.

---

## Summary

This disclosure describes a memory-management technique for accelerator (GPU/NPU/"XPU") inference
runtimes in which **all high-bandwidth memory (HBM) on a device is managed as a single paged pool
governed by a lightweight software table that device code can modify at runtime without a host/driver
call.** Free capacity is reallocated **across functionally distinct consumers** — model weights, KV
cache, activation/scratch, Mixture-of-Experts (MoE) routed buffers, and token-input buffers — at
runtime, **driven by demand the device senses on-chip**, without restarting the process and without
host virtual-memory remapping. On exhaustion the system **grows the affected region by reclaiming
free or other-domain pages and reroutes, rather than dropping work.**

---

## Technical Field

Memory management and inter-consumer capacity allocation in accelerator-based (GPU/NPU) large-model
inference runtimes that run a resident on-device control loop ("daemon") alongside host execution.

---

## Background / Problem

Accelerator inference runtimes hold several functionally distinct kinds of data in HBM — model
weights, KV cache, activations/scratch, and (for MoE models) routed expert buffers and token-input
buffers. Conventionally each kind is allocated as a separate region sized at startup, and the device
can only *dereference* existing pointers; changing any region's size requires the host to free and
re-allocate (a driver round-trip, too slow and not durable within a running step), or requires host
virtual-memory APIs. Because the device cannot itself re-lay-out memory, runtimes size data-dependent
buffers (e.g., MoE routed buffers, whose per-expert demand is known only on-device after routing) for
the worst case, wasting HBM; or they drop work on overflow. Capacity that is idle in one domain
(e.g., KV cache during a compute-heavy phase) cannot be lent to another domain (e.g., an MoE routing
spike) in flight.

---

## Description of the Disclosed Technique

### 1. Single per-device paged pool with a software table
At process start, one large allocation claims substantially all usable HBM on the device and is never
freed. It is divided arithmetically into fixed-size **pages** (`phys(idx) = base + idx × PAGE_SIZE`).
A **table held in ordinary device memory** records, using **page indices (not raw pointers)**, which
pages belong to which logical **region**. A region corresponds to a functional consumer (weights, KV,
arena, MoE-routed, token-input, swap, reserved). Region metadata (`{region_id, policy, extents[],
cursor, epoch, version}`) also lives in device memory; an optional host-visible mirror exists for
observation only.

### 2. Device-manipulable table, driver-free reassignment
Because the table is plain device memory addressed by indices, **device code reassigns pages by an
atomic write (e.g., compare-and-swap) to a table entry** — a remap in nanoseconds–microseconds, with
**no host driver call** and no hardware-MMU involvement. This contrasts with (a) host-managed block
tables and (b) hardware virtual-memory remapping, both of which require host/driver participation.

### 3. Two-loop control split
Authority is divided. A **slow (host) loop** provisions capacity at epoch boundaries: it carves the
pool, re-proportions regions, and loads/unloads models. A **fast (device) loop** assigns
already-provisioned pages to consumers every step using device atomics. The device can only
**reassign capacity the host has provisioned; it never maps or unmaps physical memory.** This
invariant bounds what device code can do while still giving device-speed elasticity.

### 4. Cross-domain elastic repartition (the central technique)
Because every consumer draws from **one** pool through the same table, free pages — including pages
freed by one domain — can be reallocated to **any other domain** at runtime. Examples: pages idle in
the KV-cache region are lent to the MoE-routed region during a routing spike and returned afterward;
loading a larger model grows the weights region by reclaiming pages from arena/KV without a process
restart. Repartition is a set of table edits plus accounting; no data copy is required for pages that
are merely reassigned while free.

### 5. Device-initiated, demand-sensed repartition
The resident on-device daemon **senses actual demand on-chip** (e.g., per-expert token counts the
instant routing completes) and **initiates** reassignment from the fast loop, or signals the slow
loop when a region must grow beyond its current provisioning. No host round-trip is needed to *learn*
demand or to *act* on it within the device's authority.

### 6. Grow-not-drop backpressure
When a region nears exhaustion, instead of dropping work the system: (a) reassigns free pages from the
pool or from a donor domain (fast loop); and/or (b) signals the host slow loop to grow the region by
claiming free pages; and/or (c) reroutes the request (e.g., MoE top-k reroute to an alternate expert)
until capacity is available. Region shrink occurs only at region-specific safe points (e.g., step
boundary for arena, layer boundary for routed buffers, model-unload for weights), enforced by epoch
fencing so no in-flight operation touches a shrinking region.

### 7. Region-typed allocators and page-unaware kernels
Each region carries a lifetime-appropriate allocator policy — **bump** (weights), **ring** (per-step
arena / per-layer routed buffers; release is an O(1) bulk reset), **slot** (swap) — making
fragmentation structurally avoidable. A **resolution step** converts a logical reference
`(region_id, offset)` to a physical pointer at job-build time, so compute kernels operate on raw
pointers and remain entirely **paging-unaware**, with zero per-element translation cost.

### 8. Buffer-lease handshake (one embodiment of cross-device exact-fit)
For data-dependent inter-device transfers (e.g., MoE all-to-all), a sender computes per-receiver
demand on-device and requests space; the **receiver grants noncontiguous page extents from its
pre-provisioned region** (device bookkeeping only) and returns the granted extent list; the sender
writes exactly into the granted extents; release is a bulk ring reset at a boundary. Denial or partial
grant triggers reroute or a grow signal (per §6) rather than a drop.

---

## Variations and Alternative Embodiments

*(Enumerated broadly so this disclosure reads on as many implementations as possible.)*

- **Device type:** GPU, NPU, or any accelerator with on-device HBM and a resident execution context;
  CUDA, ROCm/HIP, or vendor NPU primitives.
- **Backing store:** the software-paged slab as described, **or** pages backed by hardware
  virtual-memory primitives reached through the same index indirection (enabling physical defrag,
  lazy commit, or per-region peer-access grants) without changing consumers.
- **PAGE_SIZE:** any value fixed at launch (e.g., 64 KB to 8 MB); may match hardware VMM granularity.
- **Table form:** flat index array, multi-level table, or bidirectional table; entries may carry
  generation/version fields, reserved bits, or per-page state.
- **Atomic primitive:** compare-and-swap, fetch-add, or equivalent device atomic; single-block or
  multi-block contention handling.
- **Domains:** any set of functional consumers — weights, KV cache, activations/scratch, MoE routed
  buffers, token-input/output buffers, speculative-decode scratch, LoRA/adapter weights, embedding
  tables, communication staging — and any subset reallocated among one another.
- **Repartition trigger:** device-sensed demand, host policy, scheduled epochs, watermark/threshold
  crossing, or external signal; initiated by device daemon, host, or both.
- **Backpressure:** grow-by-reclaim, grow-by-donor-domain, reroute, defer-to-next-step, or temporary
  spill to host/CPU memory — in any combination; with or without token dropping as a last resort.
- **Allocator policies:** bump, ring, slot, free-list, buddy, or per-region custom; extents as lists
  or single runs.
- **Topology:** single device; multiple devices each with an independent per-device pool; or
  per-device pools coordinating via peer atomics and/or host-mediated bulk transfer. The lease/grant
  of §8 may be intra-device or inter-device.
- **Resolution timing:** at job/descriptor build, at kernel launch, or via an in-kernel indirection,
  trading per-job cost against flexibility.
- **Safe-point enforcement:** epoch fencing, reference counting of in-flight jobs, drain-and-revoke,
  or barrier-based quiescence.
- **Observability:** host-visible page-accounting mirror; leak/ownership invariants
  (every page ∈ free ∪ exactly-one-region) checked at runtime or test time.

---

## What This Improves Over (informative, non-limiting)

Host-managed paged KV caches manage one domain from the host. Hardware virtual-memory and
host-VMM-based elastic pools require host/driver participation to remap. Symmetric/pooled cross-device
schemes target a single communication domain. Worst-case or statistically-sized routed buffers waste
HBM or drop work. The technique disclosed here differs by combining a **single device-managed paged
pool**, **driver-free device-initiated reassignment**, **cross-domain runtime repartition**, and
**grow-not-drop backpressure** in one runtime.

---

*End of disclosure. Released CC0 1.0 — no rights reserved.*
