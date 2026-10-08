// src/core/device_side/daemon/decode_loop_daemon.cu — GPU self-loop decode
// state machine (issue #190 decode design §3.2). One persistent daemon CTA
// (omni_entry role 6) closes the decode loop entirely on-device:
//
//   terminal publish (cleanup CTA)  --mailbox-->  daemon polls done_gen
//   daemon: EOS / budget spent ? done : claim term_in block, write the
//           sampled token id ([1,1] F32), stamp + publish B_READY
//   JobIssuer picks the block up like any host-submitted batch, the program
//   runs (its ENTRY stage is the model's Embed SOP — review 1.3: the gather
//   is model code, the daemon only feeds ids), the head publishes the next
//   [1,2] — and the mailbox turns again.
//
// A decode step therefore costs zero host round trips: the only host action
// per sequence is alloc (arm) at admission and release at completion.
//
// QUIESCE HANDSHAKE (review 1.4 Part 2): the host no longer decides reclaim
// timing alone. The daemon keeps a per-slot turn ledger — every terminal
// publish is a finished turn (done_gen is the monotonic turn count), every
// feed owes one, every arm owes the generation's prefill turn. When an
// in_use==0 slot's ledger drains to <= 0, no kernel can still touch the
// slot's pages, and the daemon bumps DecodeLoopCtl::slot_quiesced_gen[slot]
// (device→host mailbox, edge-triggered per identity gen). The host's
// KvReleaseSequence waits for that message before returning held pages to
// the free list; on timeout the pages stay held (the safe direction).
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
    // Review 1.6: EVERY row of a terminal block is one sequence's head
    // result. A prefill terminal is [T,2] with all rows on one slot (only
    // the last row carries the sampled token — pos == prompt_len-1); a
    // batched-decode terminal is [M,2] with one row per slot. Demux per
    // slot: remember each slot's LAST row, then publish once per slot —
    // one turn per slot per block, matching the feed side (feeds[s]++ per
    // fed slot per step), so the quiesce ledger stays self-consistent.
    const float* base =
        (d_config.term_out_arena != nullptr)
            ? (const float*)((char*)d_config.term_out_arena +
                             cleaning_output->matrix_offset_bytes)
            : (const float*)cleaning_output->matrix;
    if (base == nullptr) return;
    const uint32_t pitch = (cleaning_output->token_col_cap != 0u)
                               ? cleaning_output->token_col_cap
                               : 2u;

    int last_row[MAX_DECODE_SLOTS];
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) last_row[s] = -1;
    for (uint32_t r = 0u; r < rows; r++) {
        // Review 1.4: route by sequence RESOLUTION, not by id value — the
        // row's 64-bit seq_id maps through the identity table; anything
        // else (golden runs, probe paths, non-decode request ids) resolves
        // to nothing. Loose resolution (in_use ignored) so a publish from a
        // step that raced its slot's release still lands: the daemon counts
        // that turn as the proof the step's kernel is done (review 1.4
        // Part 2 quiesce accounting).
        const int slot = KvResolveSlotLoose(cleaning_output->token_id[r].seq_id);
        if (slot >= 0 && (uint32_t)slot < MAX_DECODE_SLOTS)
            last_row[slot] = (int)r;
    }

    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) {
        if (last_row[s] < 0) continue;   // no row of this slot in the block
        DecodeSlotState& st = ctl->slot[s];
        if (st.active.load(cuda::memory_order_acquire) == 0u) {
            // Released mid-flight: the work is DONE (the publish happens
            // after the kernel's KV access), but the daemon must still
            // observe the turn or its quiesce accounting never settles.
            // Bump the mailbox WITHOUT writing done_token — the slot is
            // idle/re-arming and the arm DMA rewrites the token word anyway.
            st.done_gen.fetch_add(1u, cuda::memory_order_release);
            continue;
        }

        // Head contract: col 1 of the row is the sampled token id. Rows
        // live at the block's physical pitch (token_col_cap), like every
        // producer; col 1 of an f32 row is exact for any vocab < 2^24.
        st.done_token =
            (uint32_t)base[(uint64_t)last_row[s] * pitch + 1u];
        // Publish done_token BEFORE bumping done_gen: the poller reads
        // done_token only after observing the gen bump, so this fence +
        // release-add is the mailbox release edge (same shape as the #164
        // publish below the seam).
        __threadfence();
        st.done_gen.fetch_add(1u, cuda::memory_order_release);
    }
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

    // 2. Review 1.3: the daemon only feeds TOKEN IDS — the model's entry
    //    Embed SOP gathers the vocabulary row. One F32 id at col 0 (col 0 of
    //    the block arena; token_col_n below says the row is one wide).
    float* dst = (float*)((char*)d_config.term_in_arena +
                          blk->matrix_offset_bytes);
    if (dst == nullptr) {
        SubstrateReleaseToCleaned(blk);
        return false;
    }
    dst[0] = (float)token;

    // 3. Stamp the block meta exactly as the host feeder does.
    blk->epoch_id    = 0;
    blk->token_row_n = 1u;
    blk->token_col_n = 1u;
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
// on-device work between polls is one token-id word, far below the step's own
// kernel time; one thread keeps the state machine trivially serialized.
// ---------------------------------------------------------------------------
__device__ void DecodeLoopDaemon()
{
    if (threadIdx.x != 0u) return;

    uint32_t last_seen[MAX_DECODE_SLOTS];
    for (uint32_t i = 0; i < (uint32_t)MAX_DECODE_SLOTS; i++) last_seen[i] = 0u;
    // Quiesce accounting (review 1.4 Part 2): done_gen is a monotonic count
    // of every terminal publish this slot ever produced — one per generation
    // (the prefill's own [T,2]) plus one per fed step. The ledger:
    //   outstanding = arms + feeds - turn_wm
    // where turn_wm is the watermark of publishes this daemon has absorbed
    // (NEVER rewound — the dry-pool retry below rewinds only last_seen, the
    // feed cursor; rewinding the ledger watermark would re-count one turn
    // twice and let quiescence fire early). When outstanding drains to <= 0
    // on an in_use==0 slot, no kernel can still be touching the slot's pages
    // and the daemon publishes quiescence to the host, once per identity
    // generation. done_gen and the identity gens are monotonic, so the
    // difference needs no per-generation reset.
    uint32_t turn_wm[MAX_DECODE_SLOTS];
    uint32_t feeds[MAX_DECODE_SLOTS];
    uint32_t arms[MAX_DECODE_SLOTS];
    uint32_t prev_active[MAX_DECODE_SLOTS];
    uint32_t reported_gen[MAX_DECODE_SLOTS];
    for (uint32_t i = 0; i < (uint32_t)MAX_DECODE_SLOTS; i++) {
        turn_wm[i] = 0u; feeds[i] = 0u; arms[i] = 0u;
        prev_active[i] = 0u; reported_gen[i] = 0u;
    }

    while (ShouldRun()) {
        DecodeLoopCtl* ctl = d_config.decode_ctl;
        if (ctl == nullptr || ctl->enabled == 0u || d_config.program == nullptr) {
            __nanosleep(2000u);   // bench / unconfigured build: inert
            continue;
        }

        for (uint32_t s = 0; s < (uint32_t)MAX_DECODE_SLOTS; s++) {
            DecodeSlotState& st = ctl->slot[s];
            const uint32_t gen = st.done_gen.load(cuda::memory_order_acquire);
            // One processing pass per NEW mailbox turn (the dry-pool rewind
            // below re-arms this by rewinding last_seen). This gate is load-
            // bearing: without it the daemon re-feeds the current done_token
            // on every poll and floods the pipeline with duplicate steps.
            const bool fresh = (gen != last_seen[s]);
            if (fresh) {
                // Absorb every arrived turn into the ledger watermark — even
                // while inactive: stale publishes from a previous generation
                // must not fire a feed when the slot is re-armed, but each IS
                // a finished piece of work the ledger must credit.
                turn_wm[s] += (uint32_t)(gen - turn_wm[s]);
                last_seen[s] = gen;
            }
            const uint32_t act = st.active.load(cuda::memory_order_acquire);
            if (act != 0u && prev_active[s] == 0u) arms[s]++;
            prev_active[s] = act;

            // Quiesce publish (Part 2): an idle slot whose turn ledger has
            // drained is confirmed quiesced — edge-triggered on the identity
            // gen, never a busy bump. Every-poll (not turn-gated): the host's
            // release may be waiting on this at any moment.
            if (d_config.kv_cache != nullptr && !KvSlotInUse(s)) {
                const int64_t outstanding =
                    (int64_t)arms[s] + (int64_t)feeds[s] - (int64_t)turn_wm[s];
                if (outstanding <= 0) {
                    const uint32_t igen = d_config.kv_cache->slot_id[s].gen;
                    if (igen != reported_gen[s]) {
                        ctl->slot_quiesced_gen[s].fetch_add(
                            1u, cuda::memory_order_release);
                        reported_gen[s] = igen;
                    }
                }
            }

            if (!fresh) continue;
            if (act == 0u) continue;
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
                feeds[s]     += 1u;   // one more turn owed to the ledger
                st.remaining.fetch_sub(1u, cuda::memory_order_acq_rel);
            } else {
                // Dry term_in pool: nothing consumed, token not lost — rewind
                // the FEED cursor so the same mailbox entry re-fires next
                // poll. turn_wm is not touched: the turn was genuinely
                // absorbed once; the retry's feed will owe its own turn.
                last_seen[s] = gen - 1u;
            }
        }
        __nanosleep(d_config.rt_cfg != nullptr
                        ? d_config.rt_cfg->nanosleep_poll_delay_ns
                        : 200u);
    }
}

}  // namespace tapid
