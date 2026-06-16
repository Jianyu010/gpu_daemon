# Invention Disclosure — Device-Manipulable Paged HBM with Device-Initiated Exact-Fit Buffer Leasing

**Status:** DRAFT for patent counsel review — CONFIDENTIAL / ATTORNEY WORK PRODUCT once received by counsel
**Inventor(s):** Jianyu Long [+ any co-inventors to be named]
**Conception date:** on or before 2026-06-11 (design recorded in `doc/tapid_full_project_breakdown.md`, Tier 1 + WP9.6)
**Disclosure prepared:** 2026-06-11 · **Assessment updated:** 2026-06-15
**Working title of system:** TAPID (GPU daemon runtime)
**Companion document:** `doc/defensive_publication_pagedhbm.md` — the no-patent (defensive-publication) alternative covering the same techniques.

---

## 0. Assessment & Recommendation — READ FIRST (updated 2026-06-15)

A second prior-art pass (DeepEP issue #241; the 2026 MoE-comm papers; the 2025–26 cross-domain
elastic-memory literature) **materially downgraded** the original "combination = strong patent"
read. Honest current position:

- **Broad moat — NO.** The headline idea (device-initiated exact-demand buffer provisioning) was
  **publicly proposed in DeepEP issue #241 on 2025-06-21** — ~1 year before conception — and the
  surrounding mechanisms are blanketed by 2026 papers and NVIDIA/AMD patents. Under US first-to-file,
  an earlier *conception* does not rescue novelty against third-party publications. Broad claims face
  severe §102/§103 risk.
- **The moat is inverted from the original framing.** The **BufferLease handshake / exact-demand** is
  the *most* anticipated part (DeepEP #241; Pooled-HBM arXiv:2605.06055; NCCL EP arXiv:2603.13606).
  The **PagedHBM substrate** is the *less* anticipated part — but it too sits in a crowded space
  (cross-domain elastic memory: eLLM, MIRAGE/Oneiros, SGLang, LeanKV, kvcached, Tangram), almost all
  of which do elasticity **host/VMM-mediated**.
- **The one narrow cell that may survive:** *driver-free, device-initiated, cross-domain repartition
  of a single per-device paged pool*, with **grow-not-drop** backpressure. DeepEP #241 *discards* on
  overflow and has no elastic region; the cross-domain crowd remaps via host/VMM. The combination —
  device rewrites a software index table by CAS (no driver call), reallocates pages across functional
  domains (weights/KV/MoE-routed/…) in flight, and grows-not-drops on exhaustion — is not shown in any
  single reference. **This, not the lease, is the claim anchor.**
- **Value:** defensive / moderate. A *narrow* allowed claim is design-aroundable (the goal is reachable
  by the host-mediated routes others already publish). It deters; it does not dominate.
- **Urgency:** high *if filing at all* — closest public art is 2026-03 and 2026-05; the field
  converges monthly.

**Recommendation — choose one path (this is the comparison to weigh):**

| | **Patent (narrow)** — this document | **Defensive publication** — companion doc |
|---|---|---|
| Goal | Hold a narrow exclusive claim (substrate + grow-not-drop) | Keep TAPID free-in-topology; block others from patenting it |
| What you get | Right to exclude on a narrow mechanism | Guaranteed freedom to operate; no exclusivity |
| Cost | Attorney + prosecution; multi-year | ~Free (TDCommons); days |
| Risk | Narrow claim designed around; prior-art density | None to FTO; you forgo any monopoly |
| Detectability | Device-internal mechanism hard to detect black-box | n/a |
| Fit to stated goal ("free in topology") | Partial | **Strong** |

Given the goal is freedom (not monopoly) and the field is dense, **defensive publication is the
higher-ROI default**; a narrow provisional is worth it only if counsel sees strategic value
(fundraising / licensing / blocking a named competitor). The remainder of this document is the
*narrow-patent* path, rewritten around the **substrate + grow-not-drop** anchor so counsel can
evaluate it head-to-head.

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

## 6. Points of Novelty (reordered by defensibility, post-2026-06-15)

*Ordered most → least defensible against the verified prior art (§8). The lease, formerly "core," is
now a dependent embodiment.*

1. **Driver-free device-initiated repartition.** A device-resident loop reassigns pages by atomic
   write to a software index table held in ordinary device memory — **no host driver call, no
   hardware-MMU remap.** Distinct from the cross-domain crowd (eLLM / MIRAGE / SGLang / kvcached) that
   remaps via host/VMM. *(Anchor.)*
2. **Cross-domain elastic repartition of a single per-device pool.** One paged pool serves all
   functional consumers (weights, KV, arena, MoE-routed, token-input); free or freed pages move
   *between domains* in flight. Distinct from single-domain paging (vLLM KV-only) and from
   host-orchestrated weights↔KV remap (MIRAGE/Oneiros). *(Anchor.)*
3. **Grow-not-drop backpressure.** On exhaustion the device grows the region (reclaim free/donor-domain
   pages; signal host slider) and reroutes — never drops. DeepEP #241 (2025-06-21) does the opposite
   (discard overflow). *(The single cleanest novel coupling.)*
4. **Two-loop authority split** — host provisions capacity at epoch speed; device only *assigns*
   pre-provisioned capacity at step speed and is structurally barred from mapping/unmapping physical
   memory. *(Daylight over general device allocators; bounds the device's power.)*
5. **Index-based table entries** enabling transparent relocation and an optional hardware-VMM-backed
   embodiment without touching consumers. *(Dependent.)*
6. **Region-typed, inference-lifetime allocators** (bump/ring/slot) with O(1) bulk release at compute
   boundaries; **build-time resolution** keeping kernels page-unaware. *(Dependent.)*
7. **Device-initiated exact-fit buffer-lease rendezvous (RTS/CTS)** satisfied from the device-assignable
   region. *(Now a dependent embodiment — most anticipated part: DeepEP #241, Pooled-HBM, NCCL EP.
   Claim only as narrowed by receiver-authoritative noncontiguous extent grant + grow-not-drop + lease
   generation / admission / revoke-drain-reclaim.)*

---

## 7. Draft Claim Skeleton (inverted to the substrate anchor — for counsel to rewrite)

**Independent claim 1 (substrate + cross-domain repartition + grow-not-drop — PRIMARY):** A method for
memory management in an accelerator (XPU) inference runtime, comprising: allocating at process start a
single per-device memory pool divided into fixed-size pages; maintaining in device memory a table
whose entries are page indices grouping pages into a plurality of regions each associated with a
distinct functional consumer (e.g., model weights, key-value cache, activation scratch, routed expert
buffers); a host loop provisioning region capacity at epoch boundaries; **device code reassigning, by
atomic operation on said table and without a host driver call or alteration of a hardware
physical-to-virtual mapping, pages from one said region to another responsive to demand sensed on the
device during execution**; and, on a region approaching exhaustion, **growing said region by
reclaiming free or donor-region pages and/or signaling the host loop, and rerouting pending work, in
lieu of dropping work.**

**Independent claim 2 (substrate alone — fallback):** claim 1 without the cross-domain / grow-not-drop
limitations (the per-device paged pool + index table + two-loop device assignment).

**Dependent claims (menu, attached to claim 1):**
- the device-initiated exact-fit buffer-lease rendezvous (RTS → receiver grants noncontiguous page
  extents from a pre-provisioned region → sender writes exactly → bulk ring-reset release), with lease
  generation/identity, admission-before-payload, and revoke-drain-reclaim;
- index-based entries enabling relocation / hardware-VMM backing;
- bump/ring/slot region policies; epoch-fenced shrink at region-specific safe points; O(1) ring-reset
  release;
- build-time `(region_id, offset)`→pointer resolution with page-unaware kernels;
- control-on-CAS / data-on-DMA split; multi-device peer embodiment; MoE expert-parallel embodiment;
  NPU embodiment.

> Note vs original: claim 1 was the **combination/lease**; it is now the **substrate + cross-domain +
> grow-not-drop**, with the lease demoted to a dependent claim — because the lease is the most
> anticipated element (§8).

---

## 8. Distinctions Over Known Prior Art (verified 2026-06-15)

> Threat type: **§102** = could anticipate (discloses all limitations of a broad claim); **§103** =
> obviousness building block (distinguish by combination). All references below predate conception
> (2026-06-11).

| Reference | Date | What it teaches | Threat | Distinguishing limitation to recite |
|---|---|---|---|---|
| **DeepEP issue #241** (public GitHub) | 2025-06 | Device-side per-expert token counting + **atomic slot reservation** from a fixed (statistically-sized) buffer; **discard** overflow / defer | **§102/§103 — killer for broad claims** | Elastic device-managed region (not fixed); **grow-not-drop** (not discard); receiver-authoritative noncontiguous extent grant; cross-domain repartition |
| **Pooled-HBM / relay-free comm** (arXiv:2605.06055) | 2026-05 | Symmetric pooled HBM **across devices**; exchange exact counts+offsets; direct placement into expert windows | §103 | Single **per-device** pool; **cross-domain** (not MoE-only); driver-free device table rewrite |
| **NCCL EP** (arXiv:2603.13606) | 2026-03 | Device-initiated EP comm + compact receive layouts | §103 | Cross-domain elastic substrate + grow-not-drop, not a comm-layout compaction |
| **Cross-domain elastic memory: eLLM (2506.15155), MIRAGE/Oneiros (2507.11507), SGLang elastic, LeanKV, kvcached, Tangram** | 2025–26 | Unified / ballooning pools; weights↔KV remap; resizable pools — **host/CUDA-VMM-mediated** | §103 (closest on cross-domain) | **Driver-free device-initiated** repartition (theirs is host/VMM); two-loop "device never maps physical"; device-sensed trigger |
| **NVIDIA US2023/0315655A1** | — | Consumer publishes receive buffer+barrier+expected count; producer store-and-arrive — **intra-GPU (SM↔SM DSMEM) only** | §103 (weak; not inter-device) | Inter-device / cross-domain HBM leasing from a paged pool, not on-chip shared-memory sync |
| **Device allocators: ScatterAlloc/Halloc/Ouroboros; AMD US2021/0216368A1** | 2012–21 | Device malloc/free over a heap via CAS; device alloc from a pre-provisioned pool | §103 | Two-loop (device never maps physical); cross-domain inference-region semantics; page-unaware kernels |
| **vLLM PagedAttention** (arXiv:2309.06180) | 2023 | Host-managed block table; **KV-only**; fixed blocks | §103 | Device-managed; **whole-HBM cross-domain**; device performs assignment |
| **CUDA VMM / NVIDIA US2008/0028181, US11307993** | — | Hardware-MMU translation; driver-managed remap | §103 (diff. mechanism) | Software table in ordinary memory mutated by device code; no driver call |
| **Megakernel runtimes: Mirage MPK (2512.22219), TileRT, Hazy** | 2025 | Kernel fusion / SM scheduling | Orthogonal | Memory substrate, not compute scheduling — complementary, non-anticipatory |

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

## 10. Advantages / Commercial Significance (honestly scoped)
- **Cross-domain elasticity:** one pool lends idle capacity across functions (idle KV → MoE spike;
  grow weights for a bigger model) with **no restart and no driver/VMM call** — relaunch-free
  `LoadModel` and runtime-dialable budgets from one mechanism. Strongest and most externally-detectable
  benefit (an observer sees a bigger model shrink KV headroom without a restart or VMM-call signature).
- Reclaims HBM that worst-case routed-buffer preallocation wastes, with **zero token drops**
  (grow-not-drop). **Caveat:** quantify against *balanced* baselines (DeepEP + EPLB / aux-loss-free
  routing shrink the worst-case-vs-actual gap on purpose); savings are largest under imbalance, not
  uniform load. Do not cite a naive `O(layers × worst)` strawman.
- Device-speed elasticity (assign at step speed, provision at epoch speed) without exposing arbitrary
  device-side physical remapping.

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
- **DeepEP issue #241** (deepseek-ai/DeepEP, 2025-06-21) — device-side token counting + atomic slot reservation + overflow discard. **[Mandatory cite — closest art.]**
- Pooled-HBM / relay-free MoE comm — arXiv:2605.06055 (2026-05).
- NCCL EP — arXiv:2603.13606 (2026-03).
- Cross-domain elastic memory — eLLM (arXiv:2506.15155), MIRAGE/Oneiros (arXiv:2507.11507), SGLang elastic pools, LeanKV, kvcached, Tangram ElasticKV (arXiv:2512.01357).
- vLLM PagedAttention — Kwon et al., arXiv:2309.06180.
- Device-side GPU allocators — ScatterAlloc (2012), Halloc (2014), Ouroboros (2020); survey: Winter et al., *Are Dynamic Memory Managers on GPUs Slow?*
- Patents — NVIDIA US2008/0028181A1, US11307993 (page mapping / VA remap), US2023/0315655A1 (intra-GPU producer-consumer sync); AMD US2021/0216368A1 (device pool alloc).
- MoE context — DeepEP (DeepSeek), NVSHMEM, MegaBlocks / dropless MoE, EPLB; Paged Stashing, ECHO, HybridEP, device-initiated grouped GEMM.
- Megakernel context — Mirage MPK (arXiv:2512.22219), TileRT, Hazy Research.

---

## 13. Open Questions for Counsel
1. **Patent (narrow) vs defensive publication?** Given the §8 density and the "free-in-topology" goal,
   is a narrow provisional worth prosecuting, or is defensive publication (companion doc) the better
   instrument? (See §0 comparison.)
2. If filing: confirm the **inverted anchor** — independent claim on substrate + cross-domain
   repartition + grow-not-drop (§7 claim 1), lease demoted to dependent — is the strongest position
   over DeepEP #241 et al.
3. FTO read on **NVIDIA US2023/0315655A1, AMD US2021/0216368A1**, and the NVIDIA page-table patents
   before any product claim language.
4. Inventorship: CoordSystem machinery (built) vs the new substrate/protocol (designed).
5. Timing: provisional now vs after M5 measured numbers — weighed against the closing window (closest
   art 2026-03/05). If defensive-publishing instead, lock any to-be-claimed elements **before**
   publishing (no-grace-period jurisdictions).
