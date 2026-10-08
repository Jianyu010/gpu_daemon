// src/core/device_side/daemon/decode_loop_daemon.cu — GPU self-loop decode
// state machine (issue #190 decode design §3.2). One persistent daemon CTA
// (omni_entry role 6) closes the decode loop entirely on-device:
//
//   terminal publish (cleanup CTA)  --mailbox-->  daemon polls done_gen
//   daemon: EOS / budget spent ? done : claim term_in block, gather the
//           embedding row of the sampled token, stamp + publish B_READY
//   JobIssuer picks the block up like any host-submitted batch, the program
//   runs, the head publishes the next [1,2] — and the mailbox turns again.
//
// A decode step therefore costs zero host round trips: the only host action
// per sequence is alloc (arm) at admission and release at completion.
//
// CLAIM CONCURRENCY NOTE (term_in pools are pinned host memory, no
// system-scope RMW — see SubstrateTryClaimStatus): device claimants are race-
// free among themselves because they claim DISJOINT status pairs — the
// JobIssuer claims B_READY → B_INUSE, this daemon claims B_CLEANED →
// B_FILLING. The residual overlap is a host DrainTokenQueue fill racing a
// daemon fill on the same B_CLEANED block; the runner contract (prefill for a
// slot is submitted before the slot is armed) keeps host submissions out of
// that window in the vLLM flow. Review 1.4 removed the other caller-side
// rule ("non-decode request ids stay outside [0, MAX_DECODE_SLOTS)"):
// terminal routing and the KV binding now resolve through the sequence
// identity table instead of inspecting id values.

#include <cstdint>
#include <cuda_bf16.h>

#include "core/shared/device_config.cuh"
#include "core/shared/data_substrate.cuh"
#include "core/kv_cache/kv_cache_mgr.cuh"
#include "core/device_side/daemon/decode_loop_daemon.cuh"

namespace tapid {

// ---------------------------------------------------------------------------
// Mailbox write half — called at the terminal publish seam (cleanup CTA) for
// every program-path terminal output. Meta-only: reads the block's TokenId
// sidecar to identify the slot and the last row's col 1 for the token.
// ---------------------------------------------------------------------------
__device__ void NotifyDecodeLoopTerminal(DataBlock* cleaning_output)
{
    DecodeLoopCtl* ctl = d_config.decode_ctl;
    if (ctl == nullptr || ctl->enabled == 0u) return;
    if (cleaning_output == nullptr || cleaning_output->token_id == nullptr) return;

    const uint32_t rows = cleaning_output->token_row_n;
    if (rows == 0u) return;
    const TokenId tid = cleaning_output->token_id[rows - 1u];
    // Review 1.4: route by sequence RESOLUTION, not by id value — the row's
    // 64-bit seq_id maps through the identity table; anything else (golden
    // runs, probe paths, non-decode request ids) resolves to nothing.
    const int slot = KvResolveSlot(tid.seq_id);
    if (slot < 0) return;   // not a decode sequence

    DecodeSlotState& st = ctl->slot[slot];
    if (st.active.load(cuda::memory_order_acquire) == 0u) return;

    // [T,2] head contract: col 1 of the last row is the sampled token id.
    // Rows live at the block's physical pitch (token_col_cap), like every
    // producer; col 1 of an f32 row is exact for any vocab < 2^24.
    const float* base =
        (d_config.term_out_arena != nullptr)
            ? (const float*)((char*)d_config.term_out_arena +
                             cleaning_output->matrix_offset_bytes)
            : (const float*)cleaning_output->matrix;
    if (base == nullptr) return;
    const uint32_t pitch = (cleaning_output->token_col_cap != 0u)
                               ? cleaning_output->token_col_cap
                               : 2u;
    st.done_token = (uint32_t)base[(uint64_t)(rows - 1u) * pitch + 1u];
    // Publish done_token BEFORE bumping done_gen: the poller reads done_token
    // only after observing the gen bump, so this fence + release-add is the
    // mailbox release edge (same shape as the #164 publish below the seam).
    __threadfence();
    st.done_gen.fetch_add(1u, cuda::memory_order_release);
}

// ---------------------------------------------------------------------------
// Feed half — push one sampled token back through the model-entry door.
// Replicates the host DrainTokenQueue stamp exactly (io_interface.cu): claim
// B_CLEANED→B_FILLING, write the row at physical pitch, stamp meta + entry pc,
// TokenId sidecar {slot, pos, 1}, then publish mirror-first / authoritative
// last. Returns false (block untouched or released) when the feed could not
// be made — the caller retries on the next poll without consuming budget.
// ---------------------------------------------------------------------------
__device__ bool DecodeFeedSlot(uint32_t slot, uint32_t token, uint32_t pos)
{
    DecodeLoopCtl* ctl = d_config.decode_ctl;
    if (ctl == nullptr || d_config.program == nullptr) return false;

    // Identity gate first (review 1.4), BEFORE any block is claimed: no live
    // binding means the slot was released mid-poll — refuse the feed without
    // touching the terminal-input pool.
    const uint64_t seq = KvSlotSeqId(slot);
    if (seq == 0u) return false;

    // 1. Claim a clean terminal-input block (host-feeder handoff; see the
    //    claim-concurrency note in the file comment). SubstrateTryClaimStatus
    //    is the canonical claim: on POOL_TERMINAL it does the load/store
    //    handoff with the mirror-first rule; the B_CLEANED→B_FILLING pair is
    //    this daemon's disjoint slice of the status space.
    DataBlock* blk = nullptr;
    for (size_t i = 0; i < d_config.term_in_size && blk == nullptr; i++) {
        DataBlock* cand = d_config.term_in[i];
        if (cand == nullptr) continue;
        if (SubstrateTryClaimStatus(cand, B_CLEANED, B_FILLING)) blk = cand;
    }
    if (blk == nullptr) return false;   // pool momentarily dry — retry next poll

    // 2. Gather the embedding row (F32 feed contract; the table is BF16).
    //    ResolveWeight tolerates an unbound embed table with a zeroed desc —
    //    that is a configure/bind ordering bug, so park the slot rather than
    //    feed garbage.
    WeightRef ref{};
    ref.layer_idx = (uint16_t)ctl->embed_layer;
    ref.role      = (WeightRole)ctl->embed_role;
    ref.expert_id = WEIGHT_EXPERT_NONE;
    ref.shard_id  = 0u;
    const TensorDesc w = ResolveWeight(ref);
    const bool w_ok = (d_config.weight_pool != nullptr &&
                       d_config.weight_pool->base != nullptr &&
                       w.nbytes != 0u && token < w.shape.dim[0]);
    float* dst = (float*)((char*)d_config.term_in_arena +
                          blk->matrix_offset_bytes);
    if (!w_ok || dst == nullptr) {
        SubstrateReleaseToCleaned(blk);
        return false;
    }
    const __nv_bfloat16* row =
        (const __nv_bfloat16*)((char*)d_config.weight_pool->base +
                               w.offset_bytes) +
        (uint64_t)token * (w.stride.dim[0] ? w.stride.dim[0]
                                           : (uint64_t)ctl->hidden);
    for (uint32_t i = 0; i < ctl->hidden; i++) {
        dst[i] = __bfloat162float(row[i]);
    }

    // 3. Stamp the block meta exactly as the host feeder does.
    blk->epoch_id    = 0;
    blk->token_row_n = 1u;
    blk->token_col_n = ctl->hidden;
    blk->expert_id   = 0u;
    // request_id is the CLIENT correlation key (ResultStore key — the
    // runner fetches by the slot handle it armed); the row's true identity
    // is TokenId.seq_id, stamped below from the identity table (review 1.4).
    blk->request_id  = (uint64_t)slot;
    blk->dtype       = DType::F32;
    blk->pc          = d_config.program->entry_pc;
    blk->block_class = BlockClass{};
    blk->layer_idx   = 0;

    // 4. TokenId sidecar: identity of the fed row — pos is the absolute
    //    sequence position (the RoPE/mask authority for the M==1 operators).
    //    seq_id is the slot's host-assigned 64-bit sequence identity (review
    //    1.4), not the slot index.
    if (blk->token_id != nullptr) {
        TokenId tid{};
        tid.seq_id   = seq;
        tid.pos      = pos;
        tid.seq_rows = 1u;
        blk->token_id[0] = tid;
    }

    // 5. Publish: mirror FIRST, authoritative LAST (#164 rule, device half).
    SubstrateTerminalHintStore(blk, B_READY);
    __threadfence();
    blk->status.store(B_READY, cuda::memory_order_release);
    return true;
}

// ---------------------------------------------------------------------------
// The daemon CTA body (omni_entry role 6). Single-threaded: a decode step's
// on-device work between polls is one 5120-wide embed-row copy, well below
// the step's own kernel time; one thread keeps the state machine trivially
// serialized.
// ---------------------------------------------------------------------------
__device__ void DecodeLoopDaemon()
{
    if (threadIdx.x != 0u) return;

    uint32_t last_seen[MAX_DECODE_SLOTS];
    for (uint32_t i = 0; i < (uint32_t)MAX_DECODE_SLOTS; i++) last_seen[i] = 0u;

    while (ShouldRun()) {
        DecodeLoopCtl* ctl = d_config.decode_ctl;
        if (ctl == nullptr || ctl->enabled == 0u || d_config.program == nullptr) {
            __nanosleep(2000u);   // bench / unconfigured build: inert
            continue;
        }

        for (uint32_t s = 0; s < (uint32_t)MAX_DECODE_SLOTS; s++) {
            DecodeSlotState& st = ctl->slot[s];
            const uint32_t gen = st.done_gen.load(cuda::memory_order_acquire);
            if (gen == last_seen[s]) continue;
            last_seen[s] = gen;   // sync even when inactive: stale publishes
                                  // from a previous generation must not fire
                                  // when the slot is re-armed
            if (st.active.load(cuda::memory_order_acquire) == 0u) continue;
            if (!KvSlotInUse(s)) continue;   // host released mid-flight: cancel

            const uint32_t token = st.done_token;
            if (token == ctl->eos_id ||
                st.remaining.load(cuda::memory_order_acquire) == 0u) {
                st.done.store(1u, cuda::memory_order_release);
                continue;
            }
            if (DecodeFeedSlot(s, token, st.pos)) {
                st.pos       += 1u;
                st.fed_steps += 1u;
                st.remaining.fetch_sub(1u, cuda::memory_order_acq_rel);
            } else {
                // Dry term_in pool: nothing consumed, token not lost — rewind
                // the local cursor so the same mailbox entry re-fires next poll.
                last_seen[s] = gen - 1u;
            }
        }
        __nanosleep(d_config.rt_cfg != nullptr
                        ? d_config.rt_cfg->nanosleep_poll_delay_ns
                        : 200u);
    }
}

}  // namespace tapid
