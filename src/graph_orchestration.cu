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
            if (L.deps.load(cuda::memory_order_relaxed) != 0u ||
                L.n_jobs_expected != 0u) {
                continue;
            }
            // Zero-job and already unblocked: it can never be claimed, so it
            // retires here and releases its successors immediately.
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
        inst.n_jobs_expected.store(
            status == GraphInitStatus::Ok ? expected_sum : 0u,
            cuda::memory_order_relaxed);
        inst.n_jobs_finished.store(0u, cuda::memory_order_relaxed);

        // Every list body and every dependency count is now final. Fence once,
        // then publish — a reader that sees a ready bit sees a formed list.
        __threadfence();

        if (status == GraphInitStatus::Ok) {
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

        // Same predicate the ScoreBoardWatcher uses (CheckJobDone's counters).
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

__device__ Retire RetireJob(
    ScoreBoard* sb, const GraphProgram* graph, uint32_t list_idx, WorkerCtx& w)
{
    w.current_list = nullptr;
    if (sb == nullptr || graph == nullptr || graph->lists == nullptr) return Retire::Continue;
    GraphInstance& inst = sb->graph;
    if (list_idx >= inst.n_lists) return Retire::Continue;

    DependencyList& L = inst.lists[list_idx];
    const uint32_t expected = L.n_jobs_expected;
    // Release: everything this job wrote is visible to whoever observes the
    // completion transition.
    const uint32_t prev = L.n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
    if (prev + 1u == expected && L.tmpl_id < graph->n_lists) {
        // List completion transition — exactly one CTA per list gets here.
        const ListTemplate& T = graph->lists[L.tmpl_id];
        const uint32_t node_off = (uint32_t)L.tmpl_id - list_idx;
        DependencyList* first_succ = nullptr;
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
            if (first_succ == nullptr) first_succ = &S;
            if (S.deps.fetch_sub(1u, cuda::memory_order_acq_rel) == 1u) {
                FrontierPublish(inst.frontier, succ);
            }
        }
        // Work-first: the completer keeps succ[0] rather than going back
        // through the frontier. next_tile is the arbiter, so holding it locally
        // and having another worker steal from the same list cannot conflict.
        w.current_list = first_succ;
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
