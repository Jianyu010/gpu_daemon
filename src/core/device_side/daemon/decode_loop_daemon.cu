// src/core/device_side/daemon/decode_loop_daemon.cu — the decode BACK EDGE
// (issue #190 decode design §3.2, review 1.5). The dedicated daemon CTA
// (former omni_entry role 6) is retired: the cleanup CTA that publishes a head
// terminal (CleanupTail) closes the decode loop at that same seam —
//
//   head kernel completes -> CleanupTail (terminal branch, thread 0)
//     -> DecodeBackEdge(terminal_output):
//          per resolved slot: credit the turn ledger (turn_wm); mark EOS /
//          budget-exhausted slots done; when the producing SOP declared
//          OutputPcPolicy::DecodeBackEdge, claim ONE clean terminal-input
//          block, write the step's token ids ([M,1] F32, one row per fed
//          slot — review 1.6-b), stamp + publish B_READY. JobIssuer picks
//          the block up like any host-submitted batch, the program runs
//          ONCE for the step (its ENTRY stage is the model's Embed SOP —
//          review 1.3; the operators resolve each row's sequence per row —
//          review 1.6-a), the head publishes the next [M,2] — and the seam
//          turns again.
//
// A decode step therefore costs zero host round trips AND zero poll latency
// (the feed is composed the instant the head's cleanup runs). The consumed
// entry carrier still cycles through the NORMAL release path (the entry
// step's cleanup releases it) — the back edge does not touch it: at a
// terminal cleanup of a multi-step program the scoreboard's source is a
// work-pool carrier, and the next step's input must be a FRESH terminal-input
// block anyway (the retired DecodeFeedBatch's claim path, kept verbatim).
//
// QUIESCE HANDSHAKE (review 1.4 Part 2, re-homed in review 1.5): the ledger
// is per-slot device state now (DecodeSlotState.feeds/turn_wm). A step in
// flight is exactly feeds - turn_wm == 1 — the feed and the turn of the
// PREVIOUS step land at the same seam, so while a kernel runs (or is
// admitted but unfinished) the difference holds at 1, and it drains to 0
// when the chain retires (EOS / budget / cancel leaves the turn unpaired).
// DecodeQuiesceSweep — driven from the JobIssuer poll loop, which is ALWAYS
// running (this is precisely the idle-device gap a daemon CTA used to cover)
// — reports an in_use==0 slot whose ledger has drained by bumping
// DecodeLoopCtl::slot_quiesced_gen[slot], edge-triggered per identity gen
// (dedup state in DecodeLoopCtl::reported_gen, device-private). The host's
// KvReleaseSequence waits for that message before returning held pages to
// the free list; on timeout the pages stay held (the safe direction).
//
// LEDGER/RESIDUAL NOTES (review 1.5, honest edges):
//  * feed_seq (TP rail): the back edge stamps the block with the rail value
//    it reads at publish time, so admission (EntryAdmissible) and the rail
//    advance (NoteEntryAdmitted) stay in lockstep for the common serialized
//    case. Two cleanups publishing concurrently could stamp the same rail
//    value; the former daemon CTA never stamped feed_seq at all, so TP
//    decode was not stricter before this change. Single-device decode is the
//    v0 scope.
//  * The turn_wm++/feeds++ window inside one back edge is race-free by
//    construction: feeds++ happens only after the claim succeeds and BEFORE
//    the B_READY publish that admits the next kernel, so a sweep can only
//    see a drained ledger while genuinely nothing runs or is admitted.
//    PR#201 review finding 3 hardened this: a composer can stall in the
//    back-pressure wait between the credit and the feeds++, which makes the
//    drained window unbounded — the per-slot composing mark (set before the
//    credit, cleared on drop or after feeds++) now holds the sweep off for
//    exactly that window, so a release can complete and the slot re-arm
//    only once no composer is alive. Without it, a release+re-arm racing a
//    stalled composer let the old generation publish a stale identity into
//    the new one (polluted pos/budget/ledger; the phantom feed's turn never
//    landed, so the new chain hung on release).
//  * Cancel mid-compose (client releases while a head terminal is being
//    cleaned): the row is credited but not fed (active==0 / seq==0 gate),
//    matching the review-1.4 cancel contract.
//  * CLAIM CONCURRENCY (unchanged from the retired daemon): term_in pools
//    are pinned host memory, no system-scope RMW — device claimants are
//    race-free among themselves because they claim DISJOINT status pairs
//    (JobIssuer claims B_READY→B_INUSE, the back edge claims B_CLEANED→
//    B_FILLING). The residual host-DrainTokenQueue fill race is kept out by
//    the runner contract (a slot's prefill is submitted before the slot is
//    armed). A dry pool here means the feed is LOST (no poll loop to retry
//    any more) — it prints loudly and the chain stalls; the client observes
//    the truncation and the slot still quiesces (the turn was credited, the
//    feed never owed).

#include <cstdint>
#include <cstdio>

#include "core/shared/device_config.cuh"
#include "core/shared/data_substrate.cuh"
#include "core/shared/parallel_strategies.cuh"
#include "core/kv_cache/kv_cache_mgr.cuh"
#include "core/device_side/daemon/decode_loop_daemon.cuh"

namespace tapid {

// ---------------------------------------------------------------------------
// The back edge itself. Called from CleanupTail's terminal branch (thread 0)
// for every program-path terminal output, at the exact site where the retired
// mailbox write (NotifyDecodeLoopTerminal) used to run — BEFORE the terminal's
// own B_READY publish flip: everything this function reads from the block
// (sidecar, payload) must be read while the device still has exclusive access
// (the host drain's async sidecar/payload clears start at B_READY; see the
// seam comment in scheduler_daemons.cu for the race this closed).
//
// The producing SOP is resolved from the PROGRAM, not from any block: it is
// the program's single STEP_FLAG_TERMINAL step (the head), read under the
// program seqlock. No block-carried pc can reach this point — by the time the
// terminal cleanup runs, the head's source has already been released with the
// reserved set (ReleaseReservedSetToCleaned → SubstrateReleaseToCleaned clears
// pc), and an earlier snapshot cannot help because the release happens in the
// SAME cleanup's setup section, before the terminal branch. (Cloud-observed as
// "producing SOP unresolved (pc=4294967295)".) The SOP is a static property of
// the loaded program; nothing about the produced block changes it.
//
// Does the whole step feed (accounting + compose + claim + publish) and
// returns true when a next step was admitted; false when the terminal was
// not a decode turn (generic terminals: zero ledger traffic) or every chain
// retired (EOS / budget / cancel / refusal).
// ---------------------------------------------------------------------------
// Compose-drop for one resolved slot (PR#201 review finding 3): the composer
// is done with it WITHOUT feeding — release the composing mark so the slot's
// ledger (already credited) is again the whole quiesce story and the sweep
// can report it. Fed slots release the mark only after feeds++ takes over as
// the outstanding evidence.
__device__ __forceinline__ void ComposerDrop(DecodeLoopCtl* ctl, uint32_t s)
{
    ctl->slot[s].composing.fetch_sub(1u, cuda::memory_order_acq_rel);
}

__device__ bool DecodeBackEdge(DataBlock* cleaning_output)
{
    DecodeLoopCtl* ctl = d_config.decode_ctl;
    if (ctl == nullptr || ctl->enabled == 0u || d_config.program == nullptr)
        return false;
    if (cleaning_output == nullptr || cleaning_output->token_id == nullptr)
        return false;
    const uint32_t rows = cleaning_output->token_row_n;
    if (rows == 0u) {
        // Diagnostic (review 1.5 quiesce hunt): a 0-row terminal in a
        // decode-configured session would silently eat this turn — the
        // ledger would never drain and the release handshake would time
        // out. Say so loudly instead.
        printf("[gpu%u] decode back edge: terminal has 0 rows — turn not "
               "credited, chain stalled\n",
               d_config.self_device_id);
        return false;
    }

    // Declaration gate (#175: the model declares, the core consumes). The
    // producing SOP is the program's single terminal step (see function
    // comment), read under the program seqlock. A SOP that did not declare
    // DecodeBackEdge keeps the plain release path with zero ledger traffic.
    Step producing{};
    {
        PipelineProgram* prog = d_config.program;
        bool resolved = false;
        for (;;) {
            const uint32_t v1 = prog->version.load(cuda::memory_order_acquire);
            if (v1 & 1u) {   // writer in flight: spin until the write settles
                __nanosleep(64);
                continue;
            }
            uint32_t term_pc = INVALID_PC;
            const uint32_t n = prog->n_steps;
            for (uint32_t pc = 0u; pc < n; pc++) {
                if (prog->steps[pc].flags & STEP_FLAG_TERMINAL) {
                    term_pc = pc;
                    break;
                }
            }
            __threadfence_system();
            const uint32_t v2 = prog->version.load(cuda::memory_order_acquire);
            if (v1 == v2) {
                if (term_pc != INVALID_PC) producing = prog->steps[term_pc];
                resolved = (term_pc != INVALID_PC);
                break;
            }
            __nanosleep(64);   // torn snapshot: retry
        }
        if (!resolved) {
            printf("[gpu%u] decode back edge: program has no terminal step — "
                   "turn not credited, chain stalled\n",
                   d_config.self_device_id);
            return false;
        }
    }
    const SopLookup lk = SopFor(producing.node_kind);
    if (!lk.available || lk.sop == nullptr ||
        lk.sop->out_pc != OutputPcPolicy::DecodeBackEdge) {
        // Diagnostic (review 1.5 quiesce hunt): a program-path terminal
        // whose SOP did not declare DecodeBackEdge keeps the plain release
        // path — silent for generic programs, but in a decode-configured
        // session a terminal of the DECODE program landing here means its
        // turn was never credited (stuck ledger, release handshake times
        // out). Name the kind so the SOP mismatch is visible.
        printf("[gpu%u] decode back edge: terminal SOP kind=%u did not "
               "declare DecodeBackEdge — turn not credited\n",
               d_config.self_device_id,
               (unsigned)producing.node_kind);
        return false;
    }

    const float* out_base =
        (d_config.term_out_arena != nullptr)
            ? (const float*)((char*)d_config.term_out_arena +
                             cleaning_output->matrix_offset_bytes)
            : (const float*)cleaning_output->matrix;
    if (out_base == nullptr) return false;
    const uint32_t out_pitch = (cleaning_output->token_col_cap != 0u)
                                   ? cleaning_output->token_col_cap
                                   : 2u;

    // Review 1.6: EVERY row of a terminal block is one sequence's head
    // result. A prefill terminal is [T,2] with all rows on one slot (only
    // the last row carries the sampled token — pos == prompt_len-1); a
    // decode terminal is [M,2] with one row per slot. Demux per slot: each
    // slot's LAST row is its sample.
    int last_row[MAX_DECODE_SLOTS];
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) last_row[s] = -1;
    for (uint32_t r = 0u; r < rows; r++) {
        // Route by sequence RESOLUTION, not by id value (review 1.4): the
        // row's 64-bit seq_id maps through the identity table; anything else
        // (golden runs, probe paths, non-decode request ids) resolves to
        // nothing. Loose resolution (in_use ignored) so a publish from a
        // step that raced its slot's release still lands: that turn is the
        // proof the step's kernel is done (quiesce accounting).
        const int slot = KvResolveSlotLoose(cleaning_output->token_id[r].seq_id);
        if (slot >= 0 && (uint32_t)slot < MAX_DECODE_SLOTS) {
            last_row[slot] = (int)r;
        }
    }
    {
        // Diagnostic (review 1.5 quiesce hunt): rows that resolve to NO
        // slot credit no turn. Benign for foreign request ids, but a
        // decode terminal landing here stalls its chain's ledger — the
        // in-flight count never drains (feeds - turn_wm stuck at 1) and
        // the chain is never fed again.
        bool any_resolved = false;
        for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++)
            if (last_row[s] >= 0) { any_resolved = true; break; }
        if (!any_resolved) {
            printf("[gpu%u] decode back edge: %u terminal rows resolved to "
                   "no slot (seq_id demux empty) — turn not credited\n",
                   d_config.self_device_id, rows);
        }
    }

    // ---- 0. Mark composition outstanding for every resolved slot, BEFORE
    // the turn credit below (PR#201 review finding 3). The credit is what
    // drains the ledger, and a drained ledger is exactly the state the
    // quiesce sweep reports — so the composer's mark must be visible before
    // that drain: the sweep reads the ledger (acquire) first and the mark
    // second, and the mark's release-ordering before the credit's acq_rel
    // RMW guarantees a sweep that sees the drain also sees the mark. While
    // the mark holds, the sweep reports nothing, the release handshake
    // cannot complete, and the slot cannot re-arm — a composer (which can
    // stall arbitrarily long in the back-pressure wait below) can never
    // publish a stale identity into a reused slot.
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) {
        if (last_row[s] < 0) continue;   // no row of this slot in the block
        ctl->slot[s].composing.fetch_add(1u, cuda::memory_order_acq_rel);
    }

    // ---- 1. Credit the turns (ALL resolved slots, even cancelled ones —
    // the work happened, the ledger must settle for quiesce). Done FIRST:
    // between this and the feeds++ below, no kernel for the slot is running
    // (this turn just landed) and none is admitted (the publish comes last),
    // and the composing mark above keeps the sweep from reporting that
    // window as quiesced — the composer either counts its feed in feeds or
    // drops it, and the mark is gone by then.
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) {
        if (last_row[s] < 0) continue;   // no row of this slot in the block
        ctl->slot[s].turn_wm.fetch_add(1u, cuda::memory_order_acq_rel);
    }

    // ---- 2. Compose this step's feed rows. EOS/budget slots are marked
    // done HERE — turn consumed, no feed — exactly like the retired daemon's
    // compose did; the EOS token itself already reached the client through
    // the terminal drain. Identity is re-resolved at compose time
    // (KvSlotSeqId), mirroring the review-1.4 pre-claim identity gate.
    uint32_t b_slot[MAX_DECODE_SLOTS];
    uint32_t b_tok[MAX_DECODE_SLOTS];
    uint32_t b_pos[MAX_DECODE_SLOTS];
    uint64_t b_seq[MAX_DECODE_SLOTS];
    uint32_t n_rows = 0u;
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) {
        if (last_row[s] < 0) continue;
        DecodeSlotState& st = ctl->slot[s];
        if (st.active.load(cuda::memory_order_acquire) == 0u) {
            ComposerDrop(ctl, s);
            continue;
        }
        if (!KvSlotInUse(s)) {           // host released mid-flight: cancel
            ComposerDrop(ctl, s);
            continue;
        }
        const uint32_t token =
            (uint32_t)out_base[(uint64_t)last_row[s] * out_pitch + 1u];
        if (token == ctl->eos_id ||
            st.remaining.load(cuda::memory_order_acquire) == 0u) {
            st.done.store(1u, cuda::memory_order_release);
            ComposerDrop(ctl, s);
            continue;
        }
        const uint64_t seq = KvSlotSeqId(s);
        if (seq == 0u) {                 // released between read and compose
            ComposerDrop(ctl, s);
            continue;
        }
        // Back-pressure (paged KV): this step will write K/V at st.pos; a
        // position past the published cap is dropped by the row binding
        // (KvStateView::token_row: pos >= cap -> nullptr) and that
        // position's rows stay zero for the whole generation. Wait for the
        // external filler's set_pages to grant the position before admitting
        // the step. Release/cancel breaks the wait — the turn was already
        // credited above, so skipping the feed here matches the cancel
        // contract (credited, not fed). The composing mark holds through the
        // wait: the release may invalidate the identity but cannot COMPLETE
        // (the sweep refuses a marked slot), so the slot cannot re-arm and
        // this composer can never wake up into a reused generation.
        // Built-in-allocator slots never wait: their cap covers the whole
        // budget from alloc.
        const uint32_t need = st.pos + 1u;
        const uint32_t cap0 = KvSlotPagedCap(s);
        if (cap0 < need) {
            printf("[gpu%u] decode back edge: slot %u back-pressure wait: "
                   "need=%u cap=%u (waiting for the filler's set_pages)\n",
                   d_config.self_device_id, s, need, cap0);
            while (KvSlotPagedCap(s) < need) {
                if (st.active.load(cuda::memory_order_acquire) == 0u ||
                    !KvSlotInUse(s))
                    break;
                __nanosleep(256);
            }
            if (KvSlotPagedCap(s) < need) {
                printf("[gpu%u] decode back edge: slot %u wait aborted by "
                       "release — feed dropped\n",
                       d_config.self_device_id, s);
                ComposerDrop(ctl, s);
                continue;   // cancelled mid-wait: drop the feed
            }
            printf("[gpu%u] decode back edge: slot %u back-pressure "
                   "resolved: cap=%u\n",
                   d_config.self_device_id, s, KvSlotPagedCap(s));
        }
        // Re-validate identity after the wait (PR#201 review finding 3):
        // the cap can be granted in the same window the release invalidates
        // the slot — the wait's cap exit does not test for it, and feeding a
        // released slot would publish a turn no release can ever pair (the
        // stale identity resolves to nothing, the ledger never drains, the
        // slot gates). Re-arm cannot interleave here: the ack it waits for
        // implies the mark is zero, and this composer still holds it.
        if (st.active.load(cuda::memory_order_acquire) == 0u ||
            !KvSlotInUse(s) || KvSlotSeqId(s) != seq) {
            printf("[gpu%u] decode back edge: slot %u released during "
                   "back-pressure wait — feed dropped\n",
                   d_config.self_device_id, s);
            ComposerDrop(ctl, s);
            continue;
        }
        b_slot[n_rows] = s;
        b_tok[n_rows]  = token;
        b_pos[n_rows]  = st.pos;
        b_seq[n_rows]  = seq;
        n_rows++;
    }
    if (n_rows == 0u) {
        DecodeQuiesceSweep();
        return false;   // chain(s) retired: nothing to feed
    }

    // ---- 3. Claim ONE clean terminal-input block for the whole batch (the
    // retired DecodeFeedBatch's claim, kept verbatim: on POOL_TERMINAL the
    // canonical claim does the load/store handoff with the mirror-first
    // rule; B_CLEANED→B_FILLING is this caller's disjoint slice).
    DataBlock* blk = nullptr;
    for (size_t i = 0; i < d_config.term_in_size && blk == nullptr; i++) {
        DataBlock* cand = d_config.term_in[i];
        if (cand == nullptr) continue;
        if (SubstrateTryClaimStatus(cand, B_CLEANED, B_FILLING)) blk = cand;
    }
    if (blk == nullptr) {
        // No poll loop to retry any more (the daemon CTA rewound its cursor
        // and re-fired; the seam is one-shot) — lose the feed LOUDLY. The
        // turns are credited, so the slot still quiesces; the client sees
        // the truncation. A pool of N_TERMINAL blocks vs <= MAX_DECODE_SLOTS
        // in-flight chains makes this unreachable in v0 shapes.
        printf("[gpu%u] decode back edge: term_in pool dry — feed LOST, "
               "chain(s) stalled\n", d_config.self_device_id);
        for (uint32_t r = 0u; r < n_rows; r++) ComposerDrop(ctl, b_slot[r]);
        DecodeQuiesceSweep();
        return false;
    }
    float* dst = (float*)((char*)d_config.term_in_arena +
                          blk->matrix_offset_bytes);
    if (dst == nullptr) {
        printf("[gpu%u] decode back edge: term_in arena unresolved — "
               "feed LOST\n", d_config.self_device_id);
        SubstrateReleaseToCleaned(blk);
        for (uint32_t r = 0u; r < n_rows; r++) ComposerDrop(ctl, b_slot[r]);
        DecodeQuiesceSweep();
        return false;
    }

    // ---- 4. Ledger: the feed is owed a turn from the moment it is
    // ADMITTED. Increment feeds AFTER the claim succeeds and BEFORE the
    // B_READY publish — after the publish a kernel may start while the
    // ledger still looks drained, and a sweep would report a busy slot
    // quiesced. (Between the turn credits above and these increments
    // nothing runs and nothing is admitted, see note 1.) The composing mark
    // hands over to the ledger here: feeds first, mark second, so there is
    // no window where a sweep sees both clear while this composer is still
    // on its way to the publish.
    for (uint32_t r = 0u; r < n_rows; r++) {
        DecodeSlotState& st = ctl->slot[b_slot[r]];
        st.feeds.fetch_add(1u, cuda::memory_order_acq_rel);
        st.composing.fetch_sub(1u, cuda::memory_order_acq_rel);
    }

    // ---- 5. Stamp the block exactly as the host feeder does (io_interface)
    // and the retired DecodeFeedBatch did: one F32 token id at col 0 of each
    // row at the block's physical pitch (rows of an [M,1] block live
    // r * token_col_cap apart); the model's entry Embed SOP gathers the
    // vocabulary (review 1.3).
    const uint32_t pitch = (blk->token_col_cap != 0u) ? blk->token_col_cap : 1u;
    for (uint32_t r = 0u; r < n_rows; r++)
        dst[(size_t)r * pitch] = (float)b_tok[r];

    blk->epoch_id    = 0;
    blk->token_row_n = n_rows;
    blk->token_col_n = 1u;
    blk->expert_id   = 0u;
    blk->dtype       = DType::F32;
    blk->pc          = d_config.program->entry_pc;
    blk->block_class = BlockClass{};
    blk->layer_idx   = 0;
    // Client correlation: single-slot chains (the only shape the back edge
    // produces) keep the slot id as the ResultStore key — the host drain
    // Puts directly under it, no demux. Multi-row blocks (not produced
    // today) carry the batch-namespace key the drain demuxes per row.
    blk->request_id  =
        (n_rows == 1u)
            ? (uint64_t)b_slot[0]
            : kDecodeBatchReqIdBase +
                  ctl->batch_seq.fetch_add(1u, cuda::memory_order_acq_rel);
    // TP rail (see file comment): stamp the rail value current at publish
    // time; the JobIssuer's strict admission then advances it by exactly
    // this block.
    blk->feed_seq =
        *reinterpret_cast<volatile uint64_t*>(&tapid::ps::g_next_feed_seq);

    // TokenId sidecar: identity of each fed row — pos is the absolute
    // sequence position (the RoPE/mask authority for the M==1 operators);
    // seq_id is the slot's host-assigned 64-bit sequence identity
    // (review 1.4), not the slot index.
    if (blk->token_id != nullptr) {
        for (uint32_t r = 0u; r < n_rows; r++) {
            TokenId tid{};
            tid.seq_id   = b_seq[r];
            tid.pos      = b_pos[r];
            tid.seq_rows = 1u;
            blk->token_id[r] = tid;
        }
    }

    // ---- 6. Publish: mirror FIRST, authoritative LAST (#164 rule, device
    // half — the same shape the retired DecodeFeedBatch used).
    SubstrateTerminalHintStore(blk, B_READY);
    __threadfence();
    blk->status.store(B_READY, cuda::memory_order_release);

    // ---- 7. Commit the per-slot step state after the publish succeeded
    // (all-or-nothing like the retired feed: the dry-pool refusal above
    // consumed no budget and advanced no position).
    for (uint32_t r = 0u; r < n_rows; r++) {
        DecodeSlotState& st = ctl->slot[b_slot[r]];
        st.pos       += 1u;
        st.fed_steps += 1u;
        st.remaining.fetch_sub(1u, cuda::memory_order_acq_rel);
    }

    DecodeQuiesceSweep();
    return true;
}

// ---------------------------------------------------------------------------
// Quiesce-handshake publish (review 1.4 Part 2, re-homed review 1.5). Called
// every JobIssuer poll iteration (thread 0) and at the end of every back
// edge. An in_use==0 slot whose turn ledger has drained is confirmed
// quiesced — no kernel can still be touching its pages — UNLESS a back-edge
// composer still holds the slot's composing mark (PR#201 finding 3): the
// ledger drains at the same seam the composer starts composing the next
// feed, so the mark, not the ledger alone, is the authoritative "nothing is
// on its way to being admitted". Edge-triggered per
// identity generation via DecodeLoopCtl::reported_gen (device-private dedup:
// the sweep runs stateless from TWO call sites, so the dedup state lives in
// the ctl struct the retired daemon used to keep in CTA-local variables).
// ---------------------------------------------------------------------------
__device__ void DecodeQuiesceSweep()
{
    DecodeLoopCtl* ctl = d_config.decode_ctl;
    if (ctl == nullptr || ctl->enabled == 0u || d_config.kv_cache == nullptr)
        return;
    for (uint32_t s = 0u; s < MAX_DECODE_SLOTS; s++) {
        const bool in_use = KvSlotInUse(s);
        if (in_use) continue;
        const int64_t outstanding =
            (int64_t)ctl->slot[s].feeds.load(cuda::memory_order_acquire) -
            (int64_t)ctl->slot[s].turn_wm.load(cuda::memory_order_acquire);
        if (outstanding > 0) continue;   // a step is admitted or in flight
        // PR#201 review finding 3: a composer holds this slot's composing
        // mark — the ledger LOOKS drained (this seam's turn credit did that)
        // but a next feed is being composed, possibly stalled arbitrarily
        // long in the back-pressure wait. Report nothing until the mark
        // drops; otherwise the release handshake completes and the slot
        // re-arms under a live composer. The load is AFTER the ledger read
        // on purpose: the mark's release-RMW precedes the credit that
        // drained the ledger, so a sweep that observes the drain necessarily
        // observes the mark — reading them the other way round would open
        // the window again.
        if (ctl->slot[s].composing.load(cuda::memory_order_acquire) != 0u)
            continue;
        // L2 read: slot_id gen is host-DMA-updated (see the KvL2Read*
        // note in kv_cache_mgr.cuh).
        const uint32_t igen =
            KvL2ReadU32(&d_config.kv_cache->slot_id[s].gen);
        if (igen != ctl->reported_gen[s]) {
            ctl->slot_quiesced_gen[s].fetch_add(1u,
                                                cuda::memory_order_release);
            ctl->reported_gen[s] = igen;
        }
    }
}

}  // namespace tapid
