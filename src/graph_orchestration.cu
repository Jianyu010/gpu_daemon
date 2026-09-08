// ====================================================================
// graph_orchestration.cu — per-batch instantiation of a load-built graph.
//
// S1 scope: InitBatch only. AcquireJob / RetireJob / SampleHealth / CleanupTail
// arrive at S3–S6. This TU deliberately depends on nothing from the scheduler
// daemons: the graph is a self-contained substrate, and keeping it that way is
// what lets the runtime gate drive it without a live daemon launch.
// ====================================================================

#include "graph_orchestration.cuh"
#include "auxiliary.cuh"   // TapidGlobalClockNs

namespace tapid::graph {

namespace {

// Resolve one statically coloured slab slot to the live block behind it.
// kInvalidSlabSlot (a stage with no residual) and a slot the admitted
// ReservedSet does not cover both resolve to nullptr; thread 0 separates the
// two afterwards by re-reading the template, so a shadow run can report an
// incomplete binding without failing the batch.
__device__ inline DataBlock* SlabAt(
    DataBlock* const* slabs, uint32_t n_slabs, uint16_t slot)
{
    if (slot == kInvalidSlabSlot || slabs == nullptr || slot >= n_slabs)
        return nullptr;
    return slabs[slot];
}

}  // namespace

__device__ void InitBatch(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t pc, uint32_t rows,
    uint32_t input_cols, int32_t epoch_id, DataBlock* const* slabs,
    uint32_t n_slabs, uint32_t tid, uint32_t stride, GraphBatchStats* stats)
{
    GraphInitStatus status = GraphInitStatus::Ok;
    uint32_t list_count = 0u;
    uint32_t list_off = 0u;

    if (sb == nullptr || graph == nullptr || graph->nodes == nullptr ||
        graph->lists == nullptr) {
        status = GraphInitStatus::NoGraph;
    } else if (pc >= graph->n_nodes) {
        status = GraphInitStatus::PcOutOfRange;
    } else {
        const GraphNodeTemplate& node = graph->nodes[pc];
        list_count = node.list_count;
        list_off = node.list_off;
        if (list_count > qwen27b::kMaxListsPerNode ||
            (uint64_t)list_off + list_count > (uint64_t)graph->n_lists) {
            status = GraphInitStatus::ListCapacity;
            list_count = 0u;
        }
    }

    if (sb == nullptr) {
        // Block-uniform: every thread takes this branch or none does, so
        // returning ahead of the internal barriers is safe.
        if (tid == 0u && stats != nullptr) {
            *stats = GraphBatchStats{GraphInitStatus::NoGraph, 0u, 0u, 0u, 0u, 0u};
        }
        return;
    }
    GraphInstance& inst = sb->graph;

    // ---- phase 1 (CTA-parallel): full reset, then the live prefix ----------
    // The whole capacity is cleared, not just [0, list_count): a shorter node
    // must not leave a previous batch's counters readable behind its tail.
    for (uint32_t i = tid; i < qwen27b::kMaxListsPerNode; i += stride) {
        DependencyList& L = inst.lists[i];
        L.next_tile.store(0u, cuda::memory_order_relaxed);
        L.n_jobs_finished.store(0u, cuda::memory_order_relaxed);
        L.out = nullptr;
        for (uint32_t k = 0u; k < (uint32_t)MAX_JOB_INPUTS; k++) L.in[k] = nullptr;

        if (i < list_count) {
            const ListTemplate& T = graph->lists[list_off + i];
            L.tmpl_id = (uint16_t)(list_off + i);
            L.n_jobs_expected = ListJobsExpected(T, rows, input_cols);
            L.deps.store((uint32_t)T.n_deps, cuda::memory_order_relaxed);
        } else {
            L.tmpl_id = kInvalidTmplId;
            L.n_jobs_expected = 0u;
            L.deps.store(0u, cuda::memory_order_relaxed);
        }
    }
    for (uint32_t w = tid; w < kFrontierWords; w += stride) {
        FrontierClearWord(inst.frontier, w);
    }

    // Header binding is a separate parallel sweep so the counter sweep above
    // stays a pure stride over one cache line per list.
    for (uint32_t i = tid; i < list_count; i += stride) {
        const ListTemplate& T = graph->lists[list_off + i];
        DependencyList& L = inst.lists[i];
        L.in[0] = SlabAt(slabs, n_slabs, T.input_slot);
        if ((uint32_t)MAX_JOB_INPUTS > 1u)
            L.in[1] = SlabAt(slabs, n_slabs, T.residual_slot);
        L.out = SlabAt(slabs, n_slabs, T.output_slot);
    }

    __syncthreads();

    // ---- phase 2 (thread 0): zero-job cascade, then publish roots ----------
    // Successor indices are strictly greater than their source (T2 emits lists
    // stage-ascending and only connects stage s -> s+1), so one forward pass
    // settles the whole cascade. That invariant is checked, not assumed.
    //
    // A zero-job list retires here NO MATTER WHAT ITS DEPS ARE. Requiring
    // deps == 0 as well looks conservative and is a deadlock: under a
    // FullBarrier every list of stage s+1 depends on every list of stage s, so
    // a row group outside the batch has zero jobs AND live predecessors. It is
    // therefore skipped by a deps-gated cascade, and nothing else ever retires
    // it -- when its predecessors do finish, RetireJob pushes it to the
    // frontier, AcquireJob drains the empty list through the exhaustion branch
    // and returns false without ever calling RetireJob on it. Its successors
    // wait forever. GDN at 257 rows: stage 2 rows 3..7 own no jobs but each
    // still owed 3 deps to live stage-1 lists, so all eight stage-3 lists kept
    // 5 undischargeable deps. The watchdog reported exactly that (list 24).
    //
    // Retiring unconditionally is also the honest rule: a list with no jobs
    // will never run one, so no successor has anything to wait for.
    if (tid == 0u) {
        uint32_t expected_sum = 0u;
        uint32_t n_roots = 0u;
        uint32_t n_zero = 0u;
        uint32_t n_unbound = 0u;

        for (uint32_t i = 0u; i < list_count && status == GraphInitStatus::Ok; i++) {
            DependencyList& L = inst.lists[i];
            expected_sum += L.n_jobs_expected;
            {   // a slot the coloring assigned but the ReservedSet did not cover
                const ListTemplate& H = graph->lists[list_off + i];
                if (H.input_slot != kInvalidSlabSlot && L.in[0] == nullptr) n_unbound++;
                if ((uint32_t)MAX_JOB_INPUTS > 1u &&
                    H.residual_slot != kInvalidSlabSlot && L.in[1] == nullptr) n_unbound++;
                if (H.output_slot != kInvalidSlabSlot && L.out == nullptr) n_unbound++;
            }
            if (L.n_jobs_expected != 0u) continue;
            // No jobs: it can never be claimed, so it retires here and releases
            // its successors immediately, whatever its own deps still say.
            n_zero++;
            const ListTemplate& T = graph->lists[list_off + i];
            for (uint32_t e = 0u; e < (uint32_t)T.n_succ; e++) {
                const uint32_t edge = T.succ_off + e;
                if (graph->succ_pool == nullptr || edge >= graph->n_edges) {
                    status = GraphInitStatus::EdgeOutOfRange;
                    break;
                }
                const uint32_t succ_global = graph->succ_pool[edge];
                if (succ_global < list_off || succ_global >= list_off + list_count) {
                    status = GraphInitStatus::EdgeOutOfRange;
                    break;
                }
                const uint32_t succ = succ_global - list_off;
                if (succ <= i) { status = GraphInitStatus::BackEdge; break; }
                inst.lists[succ].deps.fetch_sub(1u, cuda::memory_order_relaxed);
            }
        }

        // Stage -> first list. Lists are emitted stage-major, so recording the
        // index where each new stage_idx first appears is exact and needs no
        // second pass over the templates.
        uint32_t stage_count = 0u;
        for (uint32_t i = 0u; i < MAX_PIPELINE_STAGES; i++)
            inst.stage_list_off[i] = 0u;
        if (status == GraphInitStatus::Ok) {
            for (uint32_t i = 0u; i < list_count; i++) {
                const uint16_t st = graph->lists[list_off + i].stage_idx;
                if (st >= MAX_PIPELINE_STAGES) { status = GraphInitStatus::ListCapacity; break; }
                if (st + 1u > stage_count) {
                    inst.stage_list_off[st] = (uint16_t)i;
                    stage_count = st + 1u;
                }
            }
        }
        inst.stage_count = (status == GraphInitStatus::Ok) ? (uint16_t)stage_count : 0u;

        inst.pc = (status == GraphInitStatus::Ok) ? pc : INVALID_PC;
        inst.n_lists = (status == GraphInitStatus::Ok) ? list_count : 0u;
        inst.epoch_id = epoch_id;
        inst.rows = rows;
        inst.input_cols = input_cols;
        inst.flags = 0u;   // the issuer re-declares this batch's gating below

        // ---- L4 sync-layer eligibility (kInstanceLayerBarrier) --------------
        // The stride + layer-arrival path needs a strict stage-major FullBarrier
        // graph with a uniform, non-zero per-list job count inside every stage:
        // the stride maps global tile t -> (stage_off + t/C, t % C), and the
        // layer barrier releases ALL next-stage lists at once. Any deviation —
        // a production SOP, a partial batch leaving zero-job tail lists, a
        // non-barrier boundary — keeps the classic per-list deps path, so this
        // flag is the single switch between the two sync mechanisms.
        if (status == GraphInitStatus::Ok) {
            bool barrier_ok = true;
            for (uint32_t s = 0u; s < (uint32_t)stage_count && barrier_ok; s++) {
                const uint32_t off = inst.stage_list_off[s];
                const uint32_t end = (s + 1u < (uint32_t)stage_count)
                                         ? (uint32_t)inst.stage_list_off[s + 1u]
                                         : list_count;
                if (end <= off) { barrier_ok = false; break; }
                const uint32_t c = inst.lists[off].n_jobs_expected;
                if (c == 0u) { barrier_ok = false; break; }
                // Partial-height admission: a short batch activates only the
                // first ceil(rows / tile_rows) row groups, so the stage's
                // remaining lists legitimately own ZERO jobs. The classic
                // uniform-C check (every list == c) rejected every sub-carrier
                // batch — the reason 4/16/64-token prefill always fell back to
                // the per-list route. Require uniform c only over the ACTIVE
                // prefix; the inactive suffix must be jobless (it is by
                // construction, but verified here against the live instance).
                const uint32_t active = ActiveRowGroups(
                    graph->lists[inst.lists[off].tmpl_id].plan, rows);
                for (uint32_t i = off; i < end; i++) {
                    const ListTemplate& T = graph->lists[inst.lists[i].tmpl_id];
                    const uint32_t jobs = inst.lists[i].n_jobs_expected;
                    if (T.row_group < active ? (jobs != c) : (jobs != 0u)) {
                        barrier_ok = false; break;
                    }
                }
                if (!barrier_ok) break;
                if (s + 1u < (uint32_t)stage_count) {
                    const uint32_t next_off = inst.stage_list_off[s + 1u];
                    const uint32_t next_end = (s + 2u < (uint32_t)stage_count)
                                                  ? (uint32_t)inst.stage_list_off[s + 2u]
                                                  : list_count;
                    // Layer-barrier boundary admission. Releasing a stage means
                    // "the WHOLE current stage is done" — so that release is sound
                    // only if no next-stage list depends on anything outside the
                    // current stage, and no current-stage list feeds anything outside
                    // the next stage. The original check demanded the exact
                    // FullBarrier count (T.n_deps == end-off) on both sides, which
                    // proved both cleanly but also excluded every production qwen27b
                    // SOP — all of them open with RmsNorm (RowStripe, so the next
                    // list's T.n_deps == 1, never the full stage count).
                    // We keep the invariant but admit a row-subset dependency: a
                    // RowStripe consumer is gated by a single producer inside the
                    // current stage, a FullBarrier consumer by all of them, and
                    // either is satisfied the instant this stage completes. Promoting
                    // such a boundary to a whole-layer gate is therefore correct —
                    // merely conservative, because it drops the row-to-row pipelining
                    // the RowStripe deps would otherwise expose. Requiring at least
                    // one in-stage producer also refuses a list that owes work to a
                    // non-adjacent stage (a true cross-stage fan-in), which the stage
                    // barrier alone cannot vouch for.
                    // Deps are recovered by inverting the CSR succ ranges: a list's
                    // producers are the node lists whose succ range names it.
                    auto within = [&](uint32_t low, uint32_t high, uint16_t id) {
                        for (uint32_t k = low; k < high; k++)
                            if (inst.lists[k].tmpl_id == id) return true;
                        return false;
                    };
                    // Every next-stage list is reachable only from THIS stage,
                    // and from at least one list inside it.
                    for (uint32_t j = next_off; j < next_end && barrier_ok; j++) {
                        const uint16_t dst = inst.lists[j].tmpl_id;
                        int n_producers = 0;
                        for (uint32_t p = list_off;
                             p < list_off + list_count && barrier_ok; p++) {
                            const ListTemplate& S = graph->lists[p];
                            if (S.n_succ == 0u) continue;
                            bool feeds_dst = false;
                            for (uint32_t e = S.succ_off; e < S.succ_off + S.n_succ;
                                 e++) {
                                if (graph->succ_pool != nullptr &&
                                    e < graph->n_edges && graph->succ_pool[e] == dst) {
                                    feeds_dst = true;
                                    break;
                                }
                            }
                            if (!feeds_dst) continue;
                            ++n_producers;
                            if (!within(off, end, (uint16_t)p)) {
                                barrier_ok = false;   // producer lives outside this stage
                                break;
                            }
                        }
                        if (barrier_ok && n_producers == 0) barrier_ok = false;
                    }
                    // Every current-stage successor is consumed by the NEXT stage.
                    for (uint32_t i = off; i < end && barrier_ok; i++) {
                        const ListTemplate& S = graph->lists[inst.lists[i].tmpl_id];
                        for (uint32_t e = S.succ_off; e < S.succ_off + S.n_succ; e++) {
                            if (graph->succ_pool != nullptr && e < graph->n_edges &&
                                !within(next_off, next_end, graph->succ_pool[e])) {
                                barrier_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (barrier_ok) inst.flags |= kInstanceLayerBarrier;
        }

        inst.n_jobs_expected.store(
            status == GraphInitStatus::Ok ? expected_sum : 0u,
            cuda::memory_order_relaxed);
        inst.n_jobs_finished.store(0u, cuda::memory_order_relaxed);

        // Every list body and every dependency count is now final. Fence once,
        // then publish — a reader that sees a ready bit sees a formed list.
        __threadfence();

        // L4 sync layer: arm the single-word stage gate — stage 0 is "released"
        // from the instant the batch is armed (the release is ordered after the
        // fence, so any worker that acquires stage_seq == 0 sees a formed
        // batch). A layer board never touches the per-list frontier: publishing
        // roots here would leave bits that nothing retires until the next
        // batch's clear, so the classic publish is skipped under
        // kInstanceLayerBarrier.
        inst.stage_seq.store(0u, cuda::memory_order_release);

        if (status == GraphInitStatus::Ok &&
            (inst.flags & kInstanceLayerBarrier) == 0u) {
            for (uint32_t i = 0u; i < list_count; i++) {
                const DependencyList& L = inst.lists[i];
                if (L.deps.load(cuda::memory_order_relaxed) == 0u &&
                    L.n_jobs_expected != 0u) {
                    FrontierPublish(inst.frontier, i);
                    n_roots++;
                }
            }
        }

        if (stats != nullptr) {
            stats->status = status;
            stats->n_lists = inst.n_lists;
            stats->n_jobs_expected = inst.n_jobs_expected.load(
                cuda::memory_order_relaxed);
            stats->n_roots = n_roots;
            stats->n_zero_lists = n_zero;
            stats->n_unbound_slots = n_unbound;
        }
    }

    __syncthreads();
}

// The first list of this node that has work left. Bounded by the node's list
// count, and every read is an ordinary load.
__device__ uint32_t FirstStuckList(const ScoreBoard* sb)
{
    const GraphInstance& inst = sb->graph;
    // Layer-barrier instances do not bump the per-list counters the scan keys
    // on, so every live list would read finished < expected and the watchdog
    // would accuse the first list of every running stage. Progress there lives
    // in the stage arrival counters; report nothing rather than a wrong list
    // (the watchdog is report-only, so this is cosmetic but honest).
    if ((inst.flags & kInstanceLayerBarrier) != 0u) return kNoStalledList;
    const uint32_t n = inst.n_lists < qwen27b::kMaxListsPerNode
                           ? inst.n_lists : qwen27b::kMaxListsPerNode;
    for (uint32_t i = 0u; i < n; i++) {
        const DependencyList& L = inst.lists[i];
        if (L.n_jobs_expected == 0u) continue;
        if (L.n_jobs_finished.load(cuda::memory_order_relaxed) < L.n_jobs_expected)
            return (uint32_t)L.tmpl_id;
    }
    return kNoStalledList;
}

__device__ void SampleHealth(
    ScoreBoard* const* sbs, uint32_t n_sb, uint64_t now_ns,
    uint32_t stall_report_ms, HealthTracker* tracker, DeviceHealth* out)
{
    if (out == nullptr || tracker == nullptr) return;
    const uint32_t limit = n_sb < (uint32_t)N_SCORE_BOARD
                               ? n_sb : (uint32_t)N_SCORE_BOARD;

    uint32_t stalled_mask = 0u;
    uint32_t complete_mask = 0u;
    uint32_t leaked_mask = 0u;
    uint32_t worst_ms = 0u;
    uint32_t stalled_list = kNoStalledList;
    uint32_t contradictions = 0u;

    for (uint32_t i = 0u; i < limit; i++) {
        ScoreBoard* sb = (sbs == nullptr) ? nullptr : sbs[i];
        if (sb == nullptr) continue;

        // One consistent read per board: every classification below is derived
        // from these four values, so "complete" and "stalled" cannot disagree
        // because of when they were sampled.
        const uint32_t in_use = sb->in_use.load(cuda::memory_order_acquire);
        const uint32_t expected = sb->n_jobs_expected.load(cuda::memory_order_acquire);
        const uint32_t finished = sb->n_jobs_finished.load(cuda::memory_order_acquire);
        const int32_t epoch = sb->epoch_id;

        // The batch-level completion predicate: the same three counters the
        // retired ScoreBoardWatcher used, read here only to classify.
        const bool complete = (in_use == 1u) && (expected > 0u) && (finished == expected);
        if (complete) complete_mask |= 1u << i;

        const bool has_outstanding_work =
            (in_use == 1u) && (expected > 0u) && (finished < expected);
        if (!has_outstanding_work) {
            tracker->last_finished[i] = finished;
            tracker->last_epoch[i] = epoch;
            tracker->last_change_ns[i] = now_ns;
            // A board nobody is using must hold no ledger slabs. This is the
            // shape issue #41 had: a batch lost, three slabs never released.
            if (in_use == 0u && sb->reserved_set.n != 0u) leaked_mask |= 1u << i;
            continue;
        }

        if (finished != tracker->last_finished[i] || epoch != tracker->last_epoch[i]) {
            tracker->last_finished[i] = finished;
            tracker->last_epoch[i] = epoch;
            tracker->last_change_ns[i] = now_ns;
            continue;
        }

        const uint64_t age_ns = now_ns >= tracker->last_change_ns[i]
                                    ? now_ns - tracker->last_change_ns[i] : 0u;
        const uint32_t age_ms = (uint32_t)(age_ns / 1000000ull);
        if (age_ms < stall_report_ms) continue;

        // Only a board this watchdog can actually reason about is reported.
        // Counters alone cannot separate "wedged" from "legitimately waiting":
        // a retained combine window holds a batch until its cohort arrives, and
        // the movement gate does exactly that for seconds at a time. If no list
        // of a live graph instance owes work, there is nothing here to call a
        // stall — say nothing rather than cry wolf.
        const uint32_t stuck = FirstStuckList(sb);
        if (stuck == kNoStalledList) continue;

        // A batch gathering rows another device still has to deliver cannot be
        // judged from here — no local counter will move until that arrival, and
        // "waiting for a peer" reads exactly like "wedged" locally.
        if ((sb->graph.flags & kInstanceAwaitsArrival) != 0u) continue;

        // A board with an outstanding worker claim is RUNNING, not wedged. A
        // long body is the opposite of a hang, and the movement gate has one
        // that deliberately sleeps 2 s per tile — the counters cannot move
        // while it runs, so age alone would call every such batch stalled.
        // Bounded, and only reached once a board is already past the threshold.
        bool worker_active = false;
        for (uint32_t w = 0u; w < (uint32_t)N_WORKERS_PER_DEVICE; w++) {
            if (sb->active_workers[w] != 0u) { worker_active = true; break; }
        }
        if (worker_active) continue;

        stalled_mask |= 1u << i;
        if (age_ms > worst_ms) worst_ms = age_ms;
        if (stalled_list == kNoStalledList) stalled_list = stuck;
        if (complete) contradictions++;   // impossible from one consistent read
    }

    out->stalled_sb_mask = stalled_mask;
    out->complete_sb_mask = complete_mask;
    out->leaked_slab_mask = leaked_mask;
    out->worst_stall_ms = worst_ms;
    out->stalled_list_id = stalled_list;
    out->contradictions += contradictions;
    out->sweep_ns = TapidGlobalClockNs() - now_ns;
    tracker->last_sweep_ns = now_ns;
    // Published last: a host that sees an advanced heartbeat has seen a fully
    // written record behind it.
    __threadfence();
    out->heartbeat += 1ull;
}

__device__ bool DeriveJob(
    ScoreBoard* sb, const GraphProgram* graph, const NodeRuntime* rt,
    uint32_t list_idx, uint32_t tile, Job* out)
{
    if (sb == nullptr || graph == nullptr || rt == nullptr || out == nullptr)
        return false;
    const GraphInstance& inst = sb->graph;
    if (list_idx >= inst.n_lists) return false;
    const uint16_t tmpl_id = inst.lists[list_idx].tmpl_id;
    if (tmpl_id >= graph->n_lists) return false;
    const ListTemplate& T = graph->lists[tmpl_id];
    const uint32_t stage = T.stage_idx;
    if (stage >= rt->n_stages || stage >= (uint32_t)MAX_PIPELINE_STAGES) return false;

    const StageRuntime& sr = rt->stage[stage];
    if (sr.strategy.decode == nullptr) return false;

    // The list owns one row group; the stage-global tile index is what the
    // strategy, the completion bitmaps and the dependency keys all speak.
    const uint32_t col_groups = ActiveColGroups(T, inst.input_cols);
    if (col_groups == 0u || tile >= col_groups) return false;
    const uint32_t global_tile = (uint32_t)T.row_group * col_groups + tile;

    const tapid::TileStrategyInput in{
        sr.batch_ctx, &sr.stage, sr.rows, sr.cols,
        sr.has_prev != 0u ? &sr.prev_plan : nullptr,
        sr.has_prev != 0u ? &sr.prev_stage : nullptr};
    tapid::DecodedTile decoded{};
    if (!sr.strategy.decode(in, sr.plan, global_tile, decoded)) return false;

    *out = rt->proto[stage];
    out->job_id = global_tile;
    out->output_row_beg = decoded.row_beg;
    out->output_row_end = decoded.row_end;
    out->output_col_beg = decoded.col_beg;
    out->output_col_end = decoded.col_end;
    out->completion_row = decoded.completion_row;
    out->completion_col = decoded.completion_col;
    out->dependency_tile = decoded.dependency_tile;
    out->dependency_row = decoded.dependency_row;
    out->dependency_col = decoded.dependency_col;
    return true;
}

namespace {

// Two-level scan from a worker-rotated word so 88 CTAs do not all probe the
// same word first.
__device__ inline uint32_t FrontierPop(GraphFrontier& f, uint32_t rotation)
{
    const uint32_t summary = f.summary[0].load(cuda::memory_order_acquire);
    if (summary == 0u) return kInvalidTmplId;
    for (uint32_t k = 0u; k < kFrontierWords; k++) {
        const uint32_t word = (rotation + k) % kFrontierWords;
        if ((summary & (1u << word)) == 0u) continue;
        const uint32_t bits = f.ready[word].load(cuda::memory_order_acquire);
        if (bits == 0u) continue;
        return word * 32u + (uint32_t)__ffs((int)bits) - 1u;
    }
    return kInvalidTmplId;
}

// ---- L4 sync-layer helpers ------------------------------------------------
// Total tiles of one stage under the kInstanceLayerBarrier invariant (uniform
// per-list job count, established at InitBatch): C x list count.
__device__ inline uint32_t StageTileTotal(const GraphInstance& inst, uint32_t stage)
{
    const uint32_t off = inst.stage_list_off[stage];
    const uint32_t end = (stage + 1u < (uint32_t)inst.stage_count)
                             ? (uint32_t)inst.stage_list_off[stage + 1u]
                             : inst.n_lists;
    // Sum over the stage's LIVE lists: on a partial-height batch the inactive
    // row-group suffix owns zero jobs, so the stage's tile total is the active
    // prefix only (uniform c over that prefix is admission-guaranteed). This is
    // what sizes the static share and the arrival participation count, so a
    // short batch must not be charged for the jobless tail.
    uint32_t total = 0u;
    for (uint32_t i = off; i < end; i++)
        total += inst.lists[i].n_jobs_expected;
    return total;
}

// Layer barrier: the arriving worker bumps the stage's arrival counter (the
// reused lists[stage_off].next_tile, zeroed per batch by InitBatch). The LAST
// arriver publishes the next stage with a SINGLE release store to the stage
// gate word (stage_seq = stage+1) — the whole publish. The per-list deps=0 +
// frontier-bit publish that preceded this was dead weight under the
// kInstanceLayerBarrier uniform-C invariant: the 64-list bitmap only ever
// flipped as one unit, and the next stage's bind needs no per-list readiness
// because the released stage's geometry is static in stage_list_off.
//
// acq_rel, not release, on the arrival counter: the last arriver must ACQUIRE
// the whole release sequence of the other arrivals, so the next stage reads
// every completed tile of this stage, not just its own. The design sketch's
// release-only would let it publish while missing other workers' tile stores.
// The stage_seq release store then orders those tiles before any next-stage
// reader's acquire of stage_seq.
//
// Returns true iff this worker is the last arriver of the FINAL stage — the
// whole batch is now complete and must be cleaned up exactly once. The worker
// loop routes that through WorkerCtx::node_complete; RetireJob stays
// completion-free in layer mode, so there is no per-tile node counter at all.

// L4 sync-layer static partition (scheme 0): worker w owns stage-global tiles
// { w, w + W, w + 2W, ... } — a pure zero-atomic stride, W = N_WORKERS_PER_DEVICE.
__device__ void LayerWorkerRange(uint32_t w, uint32_t& base, uint32_t& step)
{
    base = w; step = (uint32_t)N_WORKERS_PER_DEVICE;
}


__device__ bool SignalStageArrival(
    GraphInstance& inst, uint32_t stage, uint32_t stage_total)
{
    const uint32_t off = inst.stage_list_off[stage];
    const uint32_t participants =
        stage_total < (uint32_t)N_WORKERS_PER_DEVICE
            ? stage_total : (uint32_t)N_WORKERS_PER_DEVICE;
    const uint32_t prev =
        inst.lists[off].next_tile.fetch_add(1u, cuda::memory_order_acq_rel);
    if (prev + 1u != participants) return false;

    // I am the last arriver: this stage's work is fully done and visible.
    if (stage + 1u >= (uint32_t)inst.stage_count) {
        // Final stage: every tile of every stage has completed, and the arrival
        // acq_rel chain has made it all visible (each worker's MarkJobFinished
        // preceded its arrival in program order). Pin the completion counter so
        // any reader of n_jobs_finished sees the batch complete; the value is a
        // pure signal — the ordering was already established by the barrier.
        inst.n_jobs_finished.store(inst.n_jobs_expected.load(
            cuda::memory_order_relaxed), cuda::memory_order_relaxed);
        // stage_seq == stage_count tells parked workers no more stages are
        // coming, so they drop the 10us layer-park poll for the true-idle
        // backoff instead of spinning out the rest of the batch.
        inst.stage_seq.store((uint32_t)inst.stage_count,
                             cuda::memory_order_release);
        return true;
    }

    inst.stage_seq.store(stage + 1u, cuda::memory_order_release);
    return false;
}

}  // namespace

__device__ bool AcquireJob(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t worker_rotation,
    WorkerCtx& w, uint32_t* out_list, uint32_t* out_tile)
{
    if (sb == nullptr || graph == nullptr) {
        w.current_list = nullptr;
        w.current_sb = nullptr;
        w.stride_stage = kStrideIdleStage;
        w.stride_next = 0u;
        w.node_complete = false;
        w.share_ready = false;
        return false;
    }
    GraphInstance& inst = sb->graph;
    // Crossing to another board, or to another batch ON this board, invalidates
    // the cached list: the arena differs in the first case and the counters
    // were reset under the same address in the second. The in-flight stride is
    // bound to one board's layer, so it must be re-bound too — a stale stride
    // would map its stage-global tiles against the wrong board's lists.
    if (w.current_sb != sb || w.current_epoch != inst.epoch_id) {
        w.current_list = nullptr;
        w.current_sb = sb;
        w.current_epoch = inst.epoch_id;
        w.stride_stage = kStrideIdleStage;
        w.stride_next = 0u;
        w.node_complete = false;
        w.share_ready = false;
    }
    if (inst.n_lists == 0u) {
        w.current_list = nullptr;
        return false;
    }

    if ((inst.flags & kInstanceLayerBarrier) != 0u) {
        // ---- L4 sync layer: stride claim + per-stage arrival barrier --------
        // Bind (or re-bind) stride when the worker is not mid-flight: on first
        // entry into a layer, or after arriving and the barrier has released a
        // NEW stage. Rebinding on the released stage (stage_seq) is what lets a
        // worker cross from layer s to s+1 within the same batch — the design's
        // never-cleared UINT32_MAX sentinel would strand it forever on layer 1.
        if (w.stride_stage == kStrideIdleStage || w.stride_next == kStrideArrived) {
            // The released stage is the single stage_seq word (stored once per
            // stage boundary by the last arriver), so the bind needs no per-list
            // frontier pop: it reads the gate and sizes the share against the
            // stage's static geometry. stage_seq == stage_count means the batch
            // is fully released — nothing to bind until InitBatch re-arms.
            const uint32_t seq = inst.stage_seq.load(cuda::memory_order_acquire);
            if (seq >= (uint32_t)inst.stage_count) {
                w.current_list = nullptr;
                return false;
            }
            const uint32_t st = seq;
            if (w.stride_stage != st) {          // new layer (or first): bind
                w.stride_stage = st;
                w.stage_total = StageTileTotal(inst, st);
                uint32_t base, step;
                LayerWorkerRange(worker_rotation, base, step);
                w.stride_base = base;
                // Scheme-0 static split: floor(T/W) tiles each, plus one more for
                // the first (T % W) workers, so the whole stride [0, stage_total)
                // is covered with exactly one owner per tile and no shared tail
                // pool (zero atomics on the claim path).
                const uint32_t base_count =
                    w.stage_total / (uint32_t)N_WORKERS_PER_DEVICE;
                const uint32_t rem =
                    w.stage_total % (uint32_t)N_WORKERS_PER_DEVICE;
                w.stride_end =
                    base + (base_count + (worker_rotation < rem ? 1u : 0u)) * step;
                w.stride_next = base;            // my first stage-global tile
                // OPTION B (layer static share): the bind only SIZES the share
                // [stride_base, stride_end) and hands it back to the worker, which
                // walks it with a barrier-free DeriveJob+Tile loop and then sets
                // stride_next = stride_end to trip the exhaustion/arrival branch.
                w.share_ready = true;
                w.current_list = &inst.lists[inst.stage_list_off[st]];
                return false;
            }
            w.current_list = &inst.lists[inst.stage_list_off[st]];
            if (w.stride_next == kStrideArrived) return false; // still waiting
        }
        if (w.stride_next >= w.stride_end) {
            // Pure-static share done: every tile in [0, stage_total) is owned by
            // exactly one worker via the stride (workers 0..(T-1)%W hold one
            // more), so there is NO leftover tail pool to steal from -- arrive.
            // Non-participants (worker_rotation >= stage_total) never arrive.
            w.node_complete = worker_rotation < w.stage_total
                ? SignalStageArrival(inst, w.stride_stage, w.stage_total)
                : false;
            w.stride_next = kStrideArrived;      // sentinel: arrive once, wait
            w.current_list = nullptr;
            return false;
        }
        const uint32_t t = w.stride_next;
        w.stride_next += (uint32_t)N_WORKERS_PER_DEVICE;
        // Uniform C (InitBatch checked it): global tile t -> (off + t/C, t % C),
        // which DeriveJob's global_tile = row_group*C + tile reproduces exactly.
        const uint32_t off = inst.stage_list_off[w.stride_stage];
        const uint32_t c = inst.lists[off].n_jobs_expected;
        *out_list = off + t / c;
        *out_tile = t % c;
        return true;
    }

    DependencyList* L = w.current_list;
    // An ordinary load, not an atomic: ~30x cheaper, and being wrong only costs
    // one wasted fetch_add that the exhaustion branch below handles anyway.
    if (L == nullptr ||
        L->next_tile.load(cuda::memory_order_relaxed) >= L->n_jobs_expected) {
        const uint32_t idx = FrontierPop(inst.frontier, worker_rotation);
        if (idx == kInvalidTmplId || idx >= inst.n_lists) {
            w.current_list = nullptr;
            return false;
        }
        L = &inst.lists[idx];
        w.current_list = L;
    }

    const uint32_t list_idx = (uint32_t)(L - inst.lists);
    const uint32_t tile = L->next_tile.fetch_add(1u, cuda::memory_order_acq_rel);
    if (tile >= L->n_jobs_expected) {
        // Exhaustion transition. Exactly one worker gets tile == expected and
        // clears the ready bit; the rest just fall through and rescan.
        if (tile == L->n_jobs_expected) FrontierRetire(inst.frontier, list_idx);
        w.current_list = nullptr;
        return false;
    }

    *out_list = list_idx;
    *out_tile = tile;
    return true;
}

__device__ Retire RetireJob(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t list_idx, WorkerCtx& w)
{
    w.current_sb = sb;
    if (sb == nullptr || graph == nullptr || graph->lists == nullptr) return Retire::Continue;
    GraphInstance& inst = sb->graph;
    w.current_epoch = inst.epoch_id;
    if (list_idx >= inst.n_lists) return Retire::Continue;

    if ((inst.flags & kInstanceLayerBarrier) != 0u) {
        // L4 sync layer: no per-tile list counter, no successor walk, and no
        // per-tile node counter — the layer barrier (SignalStageArrival) owns
        // release AND completion: the final stage's last arriver fires the
        // batch-done transition exactly once and pins n_jobs_finished. There is
        // nothing left to account for on a per-tile retire.
        // current_list is deliberately left alone: the worker's stride state is
        // bound to this board's layer and must keep its affinity until the
        // batch turns (RetireJob's classic null would make a mid-stride worker
        // migrate boards and map tiles against the wrong one).
        return Retire::Continue;
    }

    w.current_list = nullptr;
    DependencyList& L = inst.lists[list_idx];
    const uint32_t expected = L.n_jobs_expected;
    // Release: everything this job wrote is visible to whoever observes the
    // completion transition.
    const uint32_t prev = L.n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
    if (prev + 1u == expected && L.tmpl_id < graph->n_lists) {
        // List completion transition — exactly one CTA per list gets here.
        const ListTemplate& T = graph->lists[L.tmpl_id];
        const uint32_t node_off = (uint32_t)L.tmpl_id - list_idx;
        DependencyList* first_unlocked = nullptr;
        for (uint32_t e = 0u; e < (uint32_t)T.n_succ; e++) {
            const uint32_t edge = T.succ_off + e;
            if (graph->succ_pool == nullptr || edge >= graph->n_edges) break;
            const uint32_t succ_global = graph->succ_pool[edge];
            if (succ_global < node_off) break;
            const uint32_t succ = succ_global - node_off;
            if (succ >= inst.n_lists) break;
            DependencyList& S = inst.lists[succ];
            // Headers were bound once at InitBatch from the load-time
            // colouring, so there is nothing to resolve here.
            if (S.deps.fetch_sub(1u, cuda::memory_order_acq_rel) == 1u &&
                S.n_jobs_expected != 0u) {
                // The zero-job case is not merely uninteresting, it is already
                // DONE: InitBatch retired every jobless list and propagated it
                // transitively. Publishing one here would cost a pop that finds
                // nothing, and reads as if the list still owed work.
                FrontierPublish(inst.frontier, succ);
                if (first_unlocked == nullptr) first_unlocked = &S;
            }
        }
        // Work-first, but only over a successor THIS completion unlocked.
        // Adopting succ[0] unconditionally is right for a chain, where the one
        // predecessor is the one that just finished — and wrong the moment a
        // list has several. Under FullBarrier every stage-N list waits on every
        // stage-(N-1) list, so the first completer would carry away a successor
        // that is still blocked and run it ahead of its remaining predecessors.
        // next_tile stays the arbiter for stealing; readiness is not its job.
        w.current_list = first_unlocked;
    }

    // SOP completion is a NODE-level verdict, not a list-level one. A row-
    // striped terminal stage has one terminal list per row group, so
    // "this list was terminal" would fire once per group; the batch is done
    // when the node's last job is done, and exactly one CTA sees that.
    // Bumped last, with release, so the CTA that observes the final value has
    // also observed every successor write above.
    const uint32_t node_done =
        inst.n_jobs_finished.fetch_add(1u, cuda::memory_order_release) + 1u;
    return node_done == inst.n_jobs_expected.load(cuda::memory_order_relaxed)
               ? Retire::SopComplete : Retire::Continue;
}

}  // namespace tapid::graph
