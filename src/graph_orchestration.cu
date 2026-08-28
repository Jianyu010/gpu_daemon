// ====================================================================
// graph_orchestration.cu — per-batch instantiation of a load-built graph.
//
// S1 scope: InitBatch only. AcquireJob / RetireJob / SampleHealth / CleanupTail
// arrive at S3–S6. This TU deliberately depends on nothing from the scheduler
// daemons: the graph is a self-contained substrate, and keeping it that way is
// what lets the runtime gate drive it without a live daemon launch.
// ====================================================================

#include "graph_orchestration.cuh"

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

}  // namespace tapid::graph
