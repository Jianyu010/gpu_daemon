#ifndef SCHEDULER_DAEMONS_CUH
#define SCHEDULER_DAEMONS_CUH

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "core/shared/buffer_types.cuh"
#include "core/shared/auxiliary.cuh"
#include "core/shared/device_config.cuh"

// S2 — the load-time interval colouring's runtime half: resolve colour -> slab
// over the bound ReservedSet, and record the ledger roles. Never touches the
// global work-pool ring. Release is unchanged and still happens once, for the
// whole set, at the SOP boundary.
//
// The colours for one node, read from the published group templates
// (tapid::graph::ReadNodeSlabSlots in graph_orchestration.cuh).
namespace tapid::graph { struct NodeSlabSlots; }
using GraphNodeSlots = tapid::graph::NodeSlabSlots;
// All-or-nothing: on shortfall it returns false having bound nothing and having
// marked nothing, so the caller's release-and-retry path stays correct.
__device__ bool BuildGraphSlabTable(ScoreBoard* sb, const GraphNodeSlots& slots,
                                    DataBlock* source, DataBlock* sink,
                                    DataBlock** table);
__device__ void MarkGraphScratchRoles(ScoreBoard* sb, const GraphNodeSlots& slots,
                                      DataBlock* const* table,
                                      DataBlock* source, DataBlock* sink);
__device__ void ReleaseScratchToSpare(ScoreBoard* sb);
// Slot of a ScoreBoard in d_config.sb[]; 0xFFFFFFFF when it is not one of them.
__device__ uint32_t ScoreBoardIndexOf(const ScoreBoard* sb);

// One JobIssuer issue attempt's view of its source. `entry_source` is decided
// once per attempt, from the source's PRE-issue state: a terminal block, or a
// work-pool block with no bound ledger (land != run), admits as an entry.
struct PipelineFrontier {
    DataBlock* block;
    BlockRef ref;
    bool program_path;
    bool entry_source;
    bool budget_admitted;
    uint32_t reserve_peak;
    Step step;
};
// The issue-attempt claim/bind/release chain, exported for the Gate-B entry
// release unit. ReleaseIssueClaims must leave the source exactly as the next
// attempt's frontier classification expects to find it.
__device__ bool ClaimPipelineSink(const PipelineFrontier& frontier, uint32_t pc_out,
                                  DataBlock** sink_out, bool allow_graph);
__device__ bool BindEntryReservedSet(ScoreBoard* sb, DataBlock* source, DataBlock* sink,
                                     uint32_t reserve_peak);
__device__ void ReleaseIssueClaims(const PipelineFrontier& frontier, DataBlock* sink,
                                   ScoreBoard* sb);
// Mode-T frontier poll, exported for the Gate-B publish-race unit: a terminal
// slot whose mirror reads B_READY before its authoritative word does must still
// be claimed once the authoritative publish lands.
__device__ DataBlock* FetchHighestPcReady(DataBlock** pool_a, size_t n_a,
                                          DataBlock** pool_b, size_t n_b);
// Masked BulkByDevice fan-out claim (one reception-ring slot per masked device),
// exported for the Gate-B ring-credit unit (issue #187 F4): credit must follow
// slot availability, because receivers release ring slots out of order.
__device__ bool ClaimMaskedFanoutOutputs(ScoreBoard* sb, DataBlock* source,
                                         DataBlock* primary_sink, uint32_t pc_out,
                                         uint32_t mask, DataBlock** outputs,
                                         BlockRef* refs);

// Step 3 substrate pull-forward (2026-07-07) — PINNED held-source lease registry. The
// substrate primitive (SubstrateClaimPinned/SubstrateReleasePinned) lives in
// data_substrate.cuh; these are the per-pc "held across firings" open/close/find over
// the real work pool. OpenPinnedSource is idempotent (same pc → reuse, no re-claim).
static const uint32_t MAX_PINNED_SLOTS = 2;
struct PinnedSourceSlot {
    uint32_t   pc;                       // INVALID_PC = free slot
    DataBlock* slabs[M_MAX];
    uint32_t   n_pinned;
};
__device__ void InitPinnedSourcesOnce();
__device__ PinnedSourceSlot* FindPinnedSource(uint32_t pc);
__device__ PinnedSourceSlot* OpenPinnedSource(uint32_t pc, uint32_t n_pinned);
__device__ void ClosePinnedSource(uint32_t pc);

template<typename T>
__device__ T* FetchBuffer(T* buf[], size_t buf_size,
                          BufferStatus old_status, BufferStatus new_status,
                          uint32_t* cursor);

__device__ void BufferCleaner(float* ref, ThreadLayout t);
__device__ void ScoreBoardResetter(ScoreBoard* sb);
// S6: the ordered completion tail, run by the worker CTA that RetireDynamicJob
// told the batch was complete. COLLECTIVE — every thread must reach it.
__device__ void CleanupTail(ScoreBoard* sb, ThreadLayout t);
__device__ uint32_t InitOutBuffer(DataBlock* ti, DataBlock* to);
// COLLECTIVE over the JobIssuer CTA: it ends on a __syncthreads(), so every
// thread must reach this call. Issue #122's 6144-store reset is gone with the
// per-stage completion bookkeeping; what remains is 16 directive copies.
__device__ void InitScoreboard(ScoreBoard* sb, int32_t epoch_id, DataBlock* input,
    DataBlock* output, const StageDirective* stages, uint32_t n_stages,
    uint32_t n_jobs_total, ThreadLayout t);

// Device-state helpers — all device state accessed via d_config
__device__ ScoreBoard* FetchScoreBoard();
__device__ ScoreBoard* FetchScoreBoardForPipeline(uint32_t n_stages);
__device__ void Termination(ScoreBoard* sb, DaemonStatusFlags status, DaemonReturnCode code);

// Zero-arg daemon entry points — all state via d_config
__device__ void JobIssuer();


















#endif
