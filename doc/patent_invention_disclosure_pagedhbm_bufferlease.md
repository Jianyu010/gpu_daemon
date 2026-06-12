# Invention Disclosure — Device-Manipulable Paged HBM with Device-Initiated Exact-Fit Buffer Leasing

**Status:** DRAFT for patent counsel review — CONFIDENTIAL / ATTORNEY WORK PRODUCT once received by counsel
**Inventor(s):** Jianyu Long [+ any co-inventors to be named]
**Conception date:** on or before 2026-06-11 (design recorded in `doc/tapid_full_project_breakdown.md`, Tier 1 + WP9.6)
**Disclosure prepared:** 2026-06-11
**Working title of system:** TAPID (GPU daemon runtime)

> Counsel note: this disclosure describes one independent invention with two cooperating parts
> (a memory substrate and a leasing protocol that runs on it). It is drafted so the **combination**
> is the primary independent claim, with each part claimable as a fallback. See §6–§7.

---

## 1. Field of the Invention

Accelerator memory management and inter-device coordination for large-language-model (LLM)
inference runtimes, specifically (a) a software-paged high-bandwidth-memory (HBM) substrate whose
page table is mutable by accelerator device code at runtime, and (b) a device-initiated
buffer-leasing protocol that assigns exact-fit memory to data-dependent transfers (e.g.,
Mixture-of-Experts routed buffers) without a host round-trip.

> Generality note: throughout this disclosure "device"/"GPU" is exemplary of an **XPU** — any
> programmable accelerator with on-device HBM and a device-resident execution context, **including
> both GPUs and NPUs**. CUDA-specific terms (`cudaMalloc`, SM, etc.) name the preferred GPU
> embodiment; the NPU embodiment uses the equivalent device primitives. Claims should recite
> "accelerator/XPU," not "GPU."

---

## 2. Background and the Problem

### 2.1 The core problem: worst-case memory layout on XPU
To remain usable — i.e., to avoid memory leakage, buffer overflow, or dropped work — accelerator
(XPU; GPU or NPU) inference runtimes lay out HBM for the **worst case**. The canonical example is
Mixture-of-Experts (MoE) expert parallelism: because the number of tokens routed to each expert is
data-dependent and only known *after* an on-device routing step, every receive buffer is
preallocated to a worst-case "capacity factor" size. The result is large, structural HBM waste
(the only alternative under current practice — under-allocating — drops tokens, i.e., leakage of
work). **This worst-case-preallocation waste is the problem the invention targets.** Rigidity, by
itself, is not the problem; rigidity is the reason this waste cannot be escaped (§2.2).

### 2.2 Why current practice cannot escape it — two structural reasons
The obvious fix is to size buffers to *actual sensed* demand rather than the worst case. Current
XPU practice cannot do this, because the memory layout is **rigid** — and the rigidity is
structural, for two compounding reasons:

1. **Malloc-plus-dereference layout.** HBM is organized as a set of fixed regions obtained by
   `malloc`-class calls and addressed by raw pointers; each region's shape is fixed at allocation
   time. Adapting to actual demand means changing the allocations themselves — not merely how they
   are used.
2. **The device can only dereference; only the host can re-allocate.** Mid-run, the XPU device can
   only *dereference* an existing HBM pointer — it cannot modify the memory layout. Any resize
   requires the host to free-then-re-`malloc`, which is (a) slow (a driver round-trip on the order
   of µs–ms) and (b) not durable across a running kernel/step. So even though actual demand becomes
   known *on the device* (e.g., post-routing token counts), the device is powerless to act on it,
   and the host is too slow to act within the step.

Together these lock the system in: rigidity (§2.2) makes the worst-case waste (§2.1) **unsolvable**
in flight. One must over-allocate (waste) or drop work (leakage); there is no in-flight path from
*sensed actual demand* to an exact-fit layout.

### 2.3 Why it is now solvable — the enabling architecture
This system already runs an **on-device daemon + host–XPU dual-execution architecture**: a resident
device daemon co-executing with the host across the whole run. Two consequences make the problem
newly tractable:
- **On-device memory-demand sensing is a reality.** The device knows actual demand the instant it
  exists (e.g., per-expert token counts the moment routing completes) — no host round-trip is needed
  to learn it.
- **The only missing piece is a flexible buffer-use strategy the device can act on.** Sensing is
  real; what is absent is any mechanism to turn sensed demand into an exact-fit allocation, blocked
  solely by §2.2.

The invention supplies exactly that missing piece, in two parts: a **device-modifiable memory
layout** (PagedHBM, §5 — removes structural reason §2.2.2) and a **device-initiated exact-fit
leasing strategy** (BufferLease, §6 — converts on-device sensed demand into precisely-sized buffers,
removing the worst-case waste of §2.1). Specific prior approaches and why none of them closes this
gap are detailed in §8.

---

## 3. Summary of the Invention

The invention is a GPU memory system with two cooperating parts:

**Part 1 — PagedHBM (device-manipulable software-paged HBM).** At process start, a single large
allocation ("slab") claims essentially all usable HBM and is never freed. The slab is divided
arithmetically into fixed-size pages. A **software page/region table held in ordinary HBM** records,
using **page indices (not raw pointers)**, which pages belong to which logical *region*. Authority
is split into **two loops**:
- a **slow (host) loop** that, at epoch boundaries, carves the slab, re-proportions region sizes
  ("sliders"), and loads/unloads models — i.e., it *provisions capacity*; and
- a **fast (device) loop** that, every step, *assigns* already-provisioned pages to consumers using
  device-side atomics (CAS) over the table — i.e., it *assigns capacity* but can **never map or
  unmap physical memory**.

Each region carries a **lifetime-typed allocator policy** (e.g., bump for weights, ring for
per-step/per-layer scratch and routed buffers, slot for swap), chosen to make fragmentation
impossible by construction. A **resolution layer** converts a logical reference `(region_id, offset)`
to a physical pointer at job-build time, so that **compute kernels are page-unaware** and operate on
raw pointers with zero per-element translation cost.

**Part 2 — BufferLease (device-initiated exact-fit leasing rendezvous).** Built on Part 1's
device-assignable substrate, a **rendezvous protocol** grants exact-fit buffers to data-dependent
transfers without a host round-trip:
1. A **sender** computes, on-GPU, the exact size each receiver needs (e.g., per-expert token counts
   known after routing) and posts a request-to-send ("RTS").
2. A **receiver**, via device-side coordination (CAS on peer-visible slots), fulfills the request by
   **leasing exact-fit page extents from its pre-provisioned region** (Part 1's fast loop / lease
   primitive) — device bookkeeping only, never physical mapping — and returns a clear-to-send ("CTS")
   carrying the granted extents ("extent book").
3. The sender writes exactly into the granted extents. The lease is **released by a bulk ring reset
   at a natural boundary** (e.g., end of layer), so no per-buffer free is needed.
4. **Backpressure is built in:** a partial/denied CTS triggers reroute (e.g., to an alternate
   expert); persistent exhaustion signals the host slow loop to *grow* the region (Part 1's slider).

The **inventive synergy** is that the lease in Part 2 is satisfied entirely by Part 1's
device-assignable region table — a device CAS, no driver call, no on-device physical remapping —
which is what makes device-initiated exact-fit buffer reservation possible at step/layer speed.

---

## 4. Detailed Description (preferred embodiment)

### 4.1 Slab and page geometry
At `tapid start`, one `cudaMalloc` (or equivalent) claims ≈ all usable HBM and is never freed. The
slab base address `slab_base` and a launch-time constant `PAGE_SIZE` (preferred default 2 MB, chosen
to match VMM granularity for an optional hardware-backed v2 and to keep the table small — on a 140 GB
device ≈ 70k entries) define page arithmetic: `phys(idx) = slab_base + idx × PAGE_SIZE`.

### 4.2 Software table in HBM, indexed not pointered
The authoritative page/region table and region metadata live in HBM (not host-pinned DRAM, because
GPU reads of pinned-mapped memory cross PCIe uncached on every access — fatal on a hot path). A
pinned-mapped *mirror* exists for host observability only. Each table entry stores a **page index**;
what an index resolves to may change without touching consumers — which also keeps an optional
hardware-VMM-backed embodiment open (the index indirection hides physical defrag / lazy commit).
A `RegionDesc{region_id, policy, extents[], cursor, epoch, version}` describes each region; regions
are **extent lists** (not single contiguous runs) so growth never requires physically adjacent pages.

### 4.3 Two-loop control split (point of novelty)
- **Slow loop (host, epoch-paced):** total carve; region re-proportioning at region-specific safe
  points; model load/unload. New host command `UpdateRegion`: **grow** = claim free pages (allowed
  anytime); **shrink** = only at safe points (arena: step boundary; routed: layer boundary; weights:
  model unload), enforced by **epoch fencing** so no in-flight job touches a shrinking region.
- **Fast loop (device, step-paced):** exact-fit page **assignment** from already-provisioned regions
  via device atomics (leases, ring cursors). The device can re-assign only what the slow loop has
  provisioned; it can never map/unmap physical memory. This is the safety invariant that
  distinguishes the design from general device-side allocators.

### 4.4 Region-typed lifetime allocators
- **bump** (weights): contiguous extents, reset only at model unload.
- **ring** (arena: reset per step; routed buffers: reset per layer): uniform lease lifetimes make a
  free-list unnecessary; release is an O(1) bulk reset.
- **slot** (swap): fixed-slot lifecycle (transplanted from the existing `SwapExpertMap` SE_* model).
Device-side atomic implementations with host-side views; `AllocContiguous(n_pages)` guarantee for
tensors needing plain strides.

### 4.5 Resolution layer (keeps kernels page-unaware)
The job-issuing device daemon resolves `(region_id, offset)` → physical pointer **at job-build time**;
the emitted `Job` carries raw pointers. Per-job translation cost; zero per-element cost. Compute
kernels are written entirely page-unaware. (Generalizes the existing JobIssuer `expert→ptr`
resolution pattern.)

### 4.6 BufferLease rendezvous (worked MoE example)
After the routing step, the sending GPU knows per-receiver page counts. It posts an RTS over the
device-initiated coordination channel (CAS on peer-visible, UVA-mapped slots; control is O(bytes)
GPU-direct, bulk data O(GB) escalates to host DMA). The receiver's fulfillment handler calls the
**lease primitive** (§4.4 ring over the routed region) to assign exact-fit extents, and returns a CTS
carrying the extent book. The sender writes exactly those extents; overlap with sender-side
permute/packing hides the handshake (budget 10–30 µs per handshake on polling daemons). Release =
ring reset at layer boundary. Partial/denied CTS → top-k reroute to an alternate expert; persistent
exhaustion → host `UpdateRegion` grow.

---

## 5. Drawings to prepare (for counsel/draftsperson)
1. Slab → pages → regions, with the index-based table and the host-only pinned mirror.
2. Two-loop control: host slow loop (carve/slider/load) vs device fast loop (assign), with the
   "device never maps physical" boundary drawn explicitly.
3. Region allocator policies (bump/ring/slot) with reset boundaries.
4. Job-build resolution path: `(region_id, offset)` → raw pointer → page-unaware kernel.
5. BufferLease sequence diagram: routing → RTS → device-side lease → CTS(extent book) → exact write
   → ring reset; with backpressure branches (reroute, host-grow).

---

## 6. Points of Novelty (the defensible hooks)

1. **A GPU memory page/region table held in ordinary device memory and mutated by GPU device code at
   runtime via atomics**, as distinct from a host-managed block table (vLLM) and a hardware-MMU page
   table (CUDA VMM). *(Core.)*
2. **A two-loop authority split** in which the host provisions capacity at epoch speed and the device
   may only *assign* pre-provisioned capacity at step speed and is structurally prevented from
   mapping/unmapping physical memory. *(This is the daylight over general device allocators.)*
3. **Index-based (not pointer-based) table entries** enabling transparent physical relocation and an
   optional hardware-VMM-backed embodiment without changing consumers.
4. **Region-typed, inference-lifetime allocator policies** (bump/ring/slot) over the shared paged
   substrate, with O(1) bulk release at natural compute boundaries.
5. **Build-time resolution of logical references to physical pointers** keeping all compute kernels
   page-unaware. *(Likely dependent.)*
6. **A device-initiated exact-fit buffer-leasing rendezvous (RTS/CTS)** that satisfies the lease from
   the device-assignable paged region of (1)–(2) — i.e., reserves exact-fit memory for a
   data-dependent transfer at device speed with no host round-trip and no on-device physical mapping.
   *(Core — strongest in combination with 1–2.)*
7. **Integrated backpressure** binding the device protocol to the host slider: denied lease → reroute;
   persistent exhaustion → host grows the region. *(Dependent.)*

---

## 7. Draft Claim Skeleton (for counsel to rewrite)

**Independent claim 1 (combination — primary):** A method for memory management in a GPU runtime,
comprising: allocating, at process start, a single device-memory slab divided into fixed-size pages;
maintaining in device memory a table whose entries are page indices grouping pages into regions;
provisioning region capacity by a host control loop at epoch boundaries; assigning, by GPU device
code via atomic operations on said table, pages of a pre-provisioned region to consumers during
execution without a host driver call and without altering a physical-to-virtual mapping; and
granting, by a device-initiated rendezvous in which a receiving GPU leases page extents of said
pre-provisioned region responsive to a request that specifies a data-dependent size computed on the
GPU, an exact-fit buffer to a sender that writes into the leased extents.

**Independent claim 2 (substrate alone — fallback):** ...the slab/index-table/two-loop assign
elements of claim 1 without the rendezvous limitation.

**Independent claim 3 (protocol alone — fallback):** ...the RTS/lease/CTS exact-fit rendezvous over
a pre-provisioned device-assignable region, without reciting the full substrate.

**Dependent claims (menu):** PAGE_SIZE as launch-time constant; index-based entries enabling
relocation / hardware-VMM backing; bump/ring/slot policies; epoch-fenced shrink at region-specific
safe points; O(1) ring-reset release at layer boundary; build-time `(region_id, offset)`→pointer
resolution with page-unaware kernels; control-on-CAS / data-on-DMA split; backpressure reroute;
exhaustion-driven host grow; HBM-resident table with host-only pinned mirror; MoE expert-parallel
embodiment; multi-GPU peer embodiment.

---

## 8. Distinctions Over Known Prior Art

| Reference | What it teaches | Distinguishing limitation to emphasize |
|---|---|---|
| **vLLM PagedAttention** (arXiv:2309.06180) | Host/CPU-managed block table; KV-cache only; fixed blocks | Device-managed table; whole-HBM, multi-region; device performs the assignment |
| **CUDA VMM / GPU MMU; NVIDIA US2008/0028181, US11307993** | Hardware-MMU translation; driver-managed mapping/remap; TLB pre-population | Software table in ordinary memory mutated by device code; no driver call; device never maps physical |
| **Device allocators: ScatterAlloc, Halloc, Ouroboros** | Massively-parallel device malloc/free over a heap via CAS | Two-loop authority split (host provisions / device only assigns, never maps); inference-typed region lifetimes; build-time resolution to page-unaware kernels |
| **DeepEP; NVSHMEM** | MoE all-to-all; worst-case recv buffers; symmetric *collective, static, equal-size* allocation | Asymmetric, post-routing, **exact-fit** lease; device-initiated per-transfer reservation from an elastic region |
| **Paged Stashing, ECHO, HybridEP, device-initiated grouped GEMM** (2025–26) | Single-device exact-token storage; hot-expert cloning; device-initiated MoE primitives | A general cross-peer **lease rendezvous** that reserves exact-fit memory from a device-manipulable paged substrate, with reroute/grow backpressure |
| **Megakernel runtimes: Mirage MPK (arXiv:2512.22219), TileRT, Hazy Research** | Kernel fusion, SM-level task graphs, persistent kernels — *compute scheduling* | Orthogonal: a memory substrate + leasing protocol, not a fusion/scheduling technique; complementary, not anticipatory |

---

## 9. Alternative Embodiments
- **Backing store:** software-paged slab (preferred) **or** hardware-VMM-backed pages reached through
  the same index indirection (v2): physical defrag, lazy commit, per-region peer-access grants.
- **PAGE_SIZE:** any launch-time value; sub-2MB if traces show small routed blocks.
- **Allocator policies:** additional per-region policies beyond bump/ring/slot.
- **Transfer domain:** MoE routed buffers (preferred) — also any data-dependent-sized transfer
  (variable-length KV, speculative-decode scratch, ragged batches).
- **Topology:** single-GPU (lease within one device) and multi-GPU peer (lease across peers via UVA
  CAS, data via host DMA).
- **Coordination transport:** peer-slot CAS (preferred) or other device-initiated signaling (e.g.,
  NVSHMEM-style one-sided ops) carrying the RTS/CTS.

---

## 10. Advantages / Commercial Significance
- Reclaims the HBM that capacity-factor preallocation wastes → **more users per device / larger model
  per chip** (the quantifiable claim), with **zero token drops**.
- Relaunch-free `LoadModel` and runtime-dialable batch/buffer sizes from one mechanism.
- Device-speed elasticity (assignment moves at step speed; capacity at epoch speed) without exposing
  the danger of arbitrary device-side physical remapping.

---

## 11. Reduction-to-Practice Status (read this before filing)

Honest status, because US is first-to-file and a provisional can rest on conception + written
description — but counsel should know what is built vs designed:

- **Designed/conceived in detail, NOT yet coded:** PagedHBM (all of Tier 1 — slab, table, two-loop,
  region allocators, slider, lease primitive, resolution layer) and the BufferLease rendezvous
  protocol (WP9.6). These exist as a detailed written specification (`doc/tapid_full_project_breakdown.md`).
- **Built and hardware-validated (the enabling machinery the protocol runs on):** the device-initiated
  coordination system — peer-slot CAS control plane (`thread_scope_system` CAS on UVA peer slots),
  the CoordSystem requester/provider/condition/fulfillment registries (~1,120 LoC, concurrency
  hardware-validated), the host heavy-action plane (device-requested host DMA with ack), expert
  migration + router map, and the persistent megakernel / JobIssuer that the resolution layer extends.
- **Precedent patterns** for the unbuilt parts already exist in the codebase (slot lifecycle via
  `SwapExpertMap`; `expert→ptr` resolution via `ExpertMapLocal`; 3-command host queue that
  `UpdateRegion` extends), supporting enablement.

**Implication:** the disclosure is enabled (a skilled GPU engineer could build it from this spec plus
the validated machinery). Recommended to **file a provisional now** on conception, then convert within
12 months — ideally after the PagedHBM + BufferLease E2E lands (milestone M5: "BufferLease measured"),
which gives actual reduction to practice and measured HBM-saving numbers for the non-provisional.

---

## 12. Prior-Art Reference List (for the IDS / counsel's search)
- vLLM PagedAttention — Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, arXiv:2309.06180.
- Mirage Persistent Kernel — arXiv:2512.22219; TileRT (github.com/tile-ai/TileRT); Hazy Research megakernel blog posts.
- Device-side GPU allocators — ScatterAlloc (2012), Halloc (2014), Ouroboros (2020); survey: Winter et al., *Are Dynamic Memory Managers on GPUs Slow?*
- NVIDIA memory/page-table patents — US2008/0028181A1 (dedicated GPU page-mapping mechanism), US11307993 (dynamic VA-range remapping); related: US9507726, US12380034.
- MoE expert parallelism — DeepEP (DeepSeek); NVSHMEM (symmetric memory, device-initiated ops); MegaBlocks / dropless MoE; Paged Stashing, ECHO, HybridEP, device-initiated grouped GEMM, NCCL EP (2025–26).

---

## 13. Open Questions for Counsel
1. File the combination as the single independent claim with substrate-only and protocol-only
   fallbacks — agreed?
2. Provisional now (conception) vs wait ~weeks for M5 E2E + measured numbers? (Recommendation: file
   provisional now; the MoE-buffer art is moving fast.)
3. Freedom-to-operate read on the NVIDIA page-table patents (§8) before any product claim language.
4. Inventorship: confirm sole vs co-inventors for the CoordSystem machinery vs the new substrate/protocol.
5. Defensive publication of any element we choose **not** to claim, to block others?
