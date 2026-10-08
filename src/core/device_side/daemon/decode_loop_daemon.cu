// src/core/device_side/daemon/decode_loop_daemon.cu — GPU self-loop decode
// state machine (issue #190 decode design §3.2). One persistent daemon CTA
// (omni_entry role 6) closes the decode loop entirely on-device:
//
//   terminal publish (cleanup CTA)  --mailbox-->  daemon polls done_gen
//   daemon: per fresh slot — EOS / budget spent ? done : compose; then claim
//           ONE term_in block, write the batch's sampled token ids ([M,1]
//           F32, one row per fed slot — review 1.6-b), stamp + publish
//           B_READY
//   JobIssuer picks the block up like any host-submitted batch, the program
//   runs ONCE for the whole step (its ENTRY stage is the model's Embed SOP —
//   review 1.3: the gather is model code, the daemon only feeds ids; the
//   operators resolve each row's sequence per row — review 1.6-a), the head
//   publishes the next [M,2] — and the mailboxes turn again.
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
#include <cstdio>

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
// Feed half — push one decode STEP for up to MAX_DECODE_SLOTS sequences as
// ONE [M,1] token-id block (review 1.6-b), so the program runs once per step
// instead of once per sequence. Rows are stamped exactly like the host
// feeder's [T,1] blocks (io_interface.cu): physical pitch token_col_cap,
// token_col_n = 1, per-row TokenId sidecar; the operators resolve each row's
// state per row (review 1.6-a). request_id is a batch-namespace key
// (kDecodeBatchReqIdBase + step counter) — the CLIENT correlation key is
// restored by the host drain, which demuxes the terminal [M,2] per row
// through the identity table and re-keys under each row's slot id.
// All-or-nothing: returns false (block untouched or released) when no block
// could be claimed — the caller retries the WHOLE batch on the next poll
// without consuming any slot's budget or feed ledger. Composed of pure row
// inputs so 1.5 can lift it to the head-completion seam (CleanupTail) as is.
// ---------------------------------------------------------------------------
__device__ bool DecodeFeedBatch(const uint32_t* tokens, const uint32_t* poses,
                                const uint64_t* seqs, uint32_t n,
                                uint64_t batch_id)
{
    if (d_config.program == nullptr || n == 0u) return false;

    // 1. Claim ONE clean terminal-input block for the whole batch (host-feeder
    //    handoff; see the claim-concurrency note in the file comment).
    //    SubstrateTryClaimStatus is the canonical claim: on POOL_TERMINAL it
    //    does the load/store handoff with the mirror-first rule; the
    //    B_CLEANED→B_FILLING pair is this daemon's disjoint slice.
    DataBlock* blk = nullptr;
    for (size_t i = 0; i < d_config.term_in_size && blk == nullptr; i++) {
        DataBlock* cand = d_config.term_in[i];
        if (cand == nullptr) continue;
        if (SubstrateTryClaimStatus(cand, B_CLEANED, B_FILLING)) blk = cand;
    }
    if (blk == nullptr) return false;   // pool momentarily dry — retry next poll

    // 2. Review 1.3: the daemon only feeds TOKEN IDS — the model's entry
    //    Embed SOP gathers the vocabulary row. One F32 id at col 0 of each
    //    row, stored at the block's physical pitch (rows of an [M,1] block
    //    live r * token_col_cap apart, exactly like the host's [T,1] feeds).
    float* dst = (float*)((char*)d_config.term_in_arena +
                          blk->matrix_offset_bytes);
    if (dst == nullptr) {
        SubstrateReleaseToCleaned(blk);
        return false;
    }
    const uint32_t pitch = (blk->token_col_cap != 0u) ? blk->token_col_cap : 1u;
    for (uint32_t r = 0; r < n; r++)
        dst[(size_t)r * pitch] = (float)tokens[r];

    // 3. Stamp the block meta exactly as the host feeder does.
    blk->epoch_id    = 0;
    blk->token_row_n = n;
    blk->token_col_n = 1u;
    blk->expert_id   = 0u;
    // request_id is the BATCH correlation key (drain-side demux marker, see
    // above); each row's true identity is TokenId.seq_id, stamped below.
    blk->request_id  = kDecodeBatchReqIdBase + batch_id;
    blk->dtype       = DType::F32;
    blk->pc          = d_config.program->entry_pc;
    blk->block_class = BlockClass{};
    blk->layer_idx   = 0;

    // 4. TokenId sidecar: identity of each fed row — pos is the absolute
    //    sequence position (the RoPE/mask authority for the M==1 operators);
    //    seq_id is the slot's host-assigned 64-bit sequence identity
    //    (review 1.4), not the slot index.
    if (blk->token_id != nullptr) {
        for (uint32_t r = 0; r < n; r++) {
            TokenId tid{};
            tid.seq_id   = seqs[r];
            tid.pos      = poses[r];
            tid.seq_rows = 1u;
            blk->token_id[r] = tid;
        }
    }

    // 5. Publish: mirror FIRST, authoritative LAST (#164 rule, device half).
    SubstrateTerminalHintStore(blk, B_READY);
    __threadfence();
    blk->status.store(B_READY, cuda::memory_order_release);
    // TEMP DEBUG (1.6-b bring-up): confirm the feed's stamped meta.
    printf("[gpu%u] feed: n=%u batch=%llu req=%llu rows=%u cols=%u pos0=%u tok0=%u seq0=%llu\n",
           d_config.self_device_id, n, (unsigned long long)batch_id,
           (unsigned long long)blk->request_id, blk->token_row_n,
           blk->token_col_n, poses[0], tokens[0],
           (unsigned long long)seqs[0]);
    return true;
}

// ---------------------------------------------------------------------------
// The daemon CTA body (omni_entry role 6). Single-threaded: a decode step's
// on-device work between polls is one batch compose + one [M,1] block stamp,
// far below the step's own kernel time; one thread keeps the state machine
// trivially serialized.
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
    uint64_t batch_seq = 0u;   // batch-namespace correlation counter (1.6-b)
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

        // ---- Phase 1: absorb turns, arms, quiesce publish (per slot) ----
        bool fresh[MAX_DECODE_SLOTS];
        for (uint32_t s = 0; s < (uint32_t)MAX_DECODE_SLOTS; s++) {
            DecodeSlotState& st = ctl->slot[s];
            const uint32_t gen = st.done_gen.load(cuda::memory_order_acquire);
            // One processing pass per NEW mailbox turn (the dry-pool rewind
            // in phase 3 re-arms this by rewinding last_seen). This gate is
            // load-bearing: without it the daemon re-feeds the current
            // done_token on every poll and floods the pipeline with
            // duplicate steps.
            fresh[s] = (gen != last_seen[s]);
            if (fresh[s]) {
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
        }

        // ---- Phase 2: compose this step's batch (review 1.6-b) ----
        // Eligible row = slot with a fresh turn that is active, still bound,
        // not EOS and not out of budget. EOS/budget slots are marked done
        // HERE — turn consumed, no feed, no retry — exactly like the per-slot
        // loop did; the EOS token itself already reached the client through
        // the terminal drain. Batch identity is re-resolved at compose time
        // (KvSlotSeqId), mirroring the old per-slot feed's pre-claim identity
        // gate (review 1.4).
        uint32_t b_slot[MAX_DECODE_SLOTS];
        uint32_t b_tok[MAX_DECODE_SLOTS];
        uint32_t b_pos[MAX_DECODE_SLOTS];
        uint64_t b_seq[MAX_DECODE_SLOTS];
        uint32_t n_rows = 0u;
        for (uint32_t s = 0; s < (uint32_t)MAX_DECODE_SLOTS; s++) {
            if (!fresh[s]) continue;
            DecodeSlotState& st = ctl->slot[s];
            if (st.active.load(cuda::memory_order_acquire) == 0u) continue;
            if (!KvSlotInUse(s)) continue;   // host released mid-flight: cancel
            const uint32_t token = st.done_token;
            if (token == ctl->eos_id ||
                st.remaining.load(cuda::memory_order_acquire) == 0u) {
                st.done.store(1u, cuda::memory_order_release);
                continue;
            }
            const uint64_t seq = KvSlotSeqId(s);
            if (seq == 0u) continue;         // released between polls: cancel
            b_slot[n_rows] = s;
            b_tok[n_rows]  = token;
            b_pos[n_rows]  = st.pos;
            b_seq[n_rows]  = seq;
            n_rows++;
        }

        // ---- Phase 3: all-or-nothing feed ----
        if (n_rows > 0u) {
            const uint64_t batch_id = batch_seq++;
            if (DecodeFeedBatch(b_tok, b_pos, b_seq, n_rows, batch_id)) {
                for (uint32_t r = 0; r < n_rows; r++) {
                    DecodeSlotState& st = ctl->slot[b_slot[r]];
                    st.pos       += 1u;
                    st.fed_steps += 1u;
                    feeds[b_slot[r]] += 1u;   // one more turn owed to the ledger
                    st.remaining.fetch_sub(1u, cuda::memory_order_acq_rel);
                }
            } else {
                // Dry term_in pool: nothing consumed, no token lost — rewind
                // the FEED cursor of every batch slot so the same mailbox
                // entries re-fire next poll. turn_wm is not touched: the
                // turns were genuinely absorbed once; the retry's feeds will
                // owe their own turns.
                for (uint32_t r = 0; r < n_rows; r++)
                    last_seen[b_slot[r]] -= 1u;
            }
        }
        __nanosleep(d_config.rt_cfg != nullptr
                        ? d_config.rt_cfg->nanosleep_poll_delay_ns
                        : 200u);
    }
}

}  // namespace tapid
