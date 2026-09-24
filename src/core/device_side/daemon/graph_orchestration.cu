// ====================================================================
// graph_orchestration.cu — per-batch instantiation of a load-built graph.
//
// Scope: InitDynamicBatch / SampleHealth. The retired per-tile CSR
// runtime (InitBatch / AcquireJob / RetireJob) is gone; the group-
// realized dynamic graph (InitDynamicBatch / AcquireDynamicJob /
// RetireDynamicJob) is the only runtime path. This TU deliberately
// depends on nothing from the scheduler daemons: the graph is a
// self-contained substrate, and keeping it that way is what lets the
// runtime gate drive it without a live daemon launch.
// ====================================================================

#include "core/device_side/daemon/graph_orchestration.cuh"
#include "core/shared/auxiliary.cuh"   // TapidGlobalClockNs

namespace tapid::graph {

__device__ void InitDynamicBatch(
    ScoreBoard* sb, const GraphProgram* graph, const NodeRuntime* rt,
    uint32_t pc, int32_t epoch_id, uint32_t tid, uint32_t stride,
    GraphBatchStats* stats)
{
    if (sb == nullptr || sb->dynamic_graph == nullptr) {
        if (tid == 0u && stats != nullptr) {
            *stats = GraphBatchStats{GraphInitStatus::NoGraph, 0u, 0u, 0u, 0u, 0u};
        }
        return;
    }

    DynamicGraphInstance& inst = *sb->dynamic_graph;
    for (uint32_t i = tid; i < kDynamicMaxLists; i += stride) {
        DynamicListState& list = inst.lists[i];
        list.deps.store(0u, cuda::memory_order_relaxed);
        list.next_job.store(0u, cuda::memory_order_relaxed);
        list.jobs_finished.store(0u, cuda::memory_order_relaxed);
        list.jobs_expected = 0u;
        list.list_id = i;
        list.group_id = 0u;
    }
    for (uint32_t word = tid; word < kDynamicFrontierWords; word += stride) {
        inst.frontier.ready[word].store(0u, cuda::memory_order_relaxed);
    }
    for (uint32_t word = tid; word < kDynamicFrontierSummaryWords; word += stride) {
        inst.frontier.summary[word].store(0u, cuda::memory_order_relaxed);
    }
    __syncthreads();

    if (tid == 0u) {
        GraphInitStatus status = GraphInitStatus::Ok;
        uint32_t roots = 0u;
        uint32_t zero_lists = 0u;
        uint32_t expected_total = 0u;
        inst.n_groups = 0u;
        inst.n_lists = 0u;
        inst.rows = 0u;
        inst.pc = INVALID_PC;
        inst.epoch_id = epoch_id;
        inst.flags = 0u;
        inst.jobs_expected_total.store(0u, cuda::memory_order_relaxed);
        inst.jobs_finished_total.store(0u, cuda::memory_order_relaxed);

        if (graph == nullptr || rt == nullptr || graph->group_nodes == nullptr ||
            graph->groups == nullptr) {
            status = GraphInitStatus::NoGraph;
        } else if (pc >= graph->n_group_nodes) {
            status = GraphInitStatus::PcOutOfRange;
        } else {
            const GroupNodeTemplate& node = graph->group_nodes[pc];
            if (node.group_count == 0u ||
                node.group_count > kDynamicMaxGroups ||
                (uint64_t)node.group_off + node.group_count > graph->n_groups ||
                rt->n_stages != node.group_count) {
                status = GraphInitStatus::ListCapacity;
            } else {
                inst.n_groups = node.group_count;
                for (uint32_t group_idx = 0u;
                     group_idx < node.group_count && status == GraphInitStatus::Ok;
                     ++group_idx) {
                    const ListGroupTemplate& tmpl =
                        graph->groups[node.group_off + group_idx];
                    const StageRuntime& stage_rt = rt->stage[group_idx];
                    const RuntimeStageShape shape = ResolveStageShape(
                        StageDirectiveShape(stage_rt.stage), stage_rt.stage.dep,
                        stage_rt.rows, stage_rt.cols, stage_rt.choice,
                        stage_rt.reduction_width, stage_rt.row_segments);
                    if (!shape.valid ||
                        inst.n_lists + shape.lists_used > kDynamicMaxLists) {
                        status = GraphInitStatus::ListCapacity;
                        break;
                    }
                    DynamicGroupState& group = inst.groups[group_idx];
                    group.group_id = group_idx;
                    group.list_base = inst.n_lists;
                    group.list_count = shape.lists_used;
                    group.rows = stage_rt.rows;
                    group.cols = stage_rt.cols;
                    group.shape = shape;
                    group.stage = stage_rt.stage;
                    (void)tmpl;
                    for (uint32_t local = 0u; local < group.list_count; ++local) {
                        DynamicListState& list = inst.lists[inst.n_lists];
                        list.group_id = group_idx;
                        list.jobs_expected = JobsInStageList(shape, local);
                        expected_total += list.jobs_expected;
                        if (list.jobs_expected == 0u) ++zero_lists;
                        ++inst.n_lists;
                    }
                    if (group_idx == 0u) inst.rows = stage_rt.rows;
                }
            }
        }

        if (status == GraphInitStatus::Ok) {
            for (uint32_t group_idx = 1u; group_idx < inst.n_groups; ++group_idx) {
                const DynamicGroupState& previous = inst.groups[group_idx - 1u];
                const DynamicGroupState& current = inst.groups[group_idx];
                for (uint32_t dst = 0u; dst < current.list_count; ++dst) {
                    uint32_t dst_beg = 0u, dst_end = 0u;
                    if (!StageListRows(current.shape, dst, &dst_beg, &dst_end)) {
                        status = GraphInitStatus::ListCapacity;
                        break;
                    }
                    uint32_t deps = 0u;
                    for (uint32_t src = 0u; src < previous.list_count; ++src) {
                        if (current.stage.dep == StageDependency::FullBarrier) {
                            ++deps;
                            continue;
                        }
                        uint32_t src_beg = 0u, src_end = 0u;
                        if (!StageListRows(previous.shape, src, &src_beg, &src_end)) {
                            status = GraphInitStatus::ListCapacity;
                            break;
                        }
                        if (src_beg < dst_end && dst_beg < src_end) ++deps;
                    }
                    inst.lists[current.list_base + dst].deps.store(
                        deps, cuda::memory_order_relaxed);
                }
            }
        }

        if (status == GraphInitStatus::Ok) {
            inst.pc = pc;
            inst.jobs_expected_total.store(expected_total,
                                           cuda::memory_order_relaxed);
            __threadfence();
            if (inst.n_groups != 0u) {
                const DynamicGroupState& root = inst.groups[0];
                for (uint32_t local = 0u; local < root.list_count; ++local) {
                    const uint32_t list_idx = root.list_base + local;
                    if (inst.lists[list_idx].jobs_expected != 0u) {
                        DynamicFrontierPublish(inst.frontier, list_idx);
                        ++roots;
                    }
                }
            }
        } else {
            inst.n_groups = 0u;
            inst.n_lists = 0u;
            inst.jobs_expected_total.store(0u, cuda::memory_order_relaxed);
        }

        if (stats != nullptr) {
            *stats = GraphBatchStats{status, inst.n_lists,
                                     status == GraphInitStatus::Ok
                                         ? expected_total : 0u,
                                     roots, zero_lists, 0u};
        }
    }
    __syncthreads();
}

// The first list of this node that has work left. Bounded by the node's list
// count, and every read is an ordinary load.
__device__ uint32_t FirstStuckDynamicList(const ScoreBoard* sb)
{
    if (sb == nullptr || sb->dynamic_graph == nullptr)
        return kNoStalledList;
    const DynamicGraphInstance& inst = *sb->dynamic_graph;
    const uint32_t n = inst.n_lists < kDynamicMaxLists
                           ? inst.n_lists : kDynamicMaxLists;
    for (uint32_t i = 0u; i < n; i++) {
        const DynamicListState& list = inst.lists[i];
        if (list.jobs_expected == 0u) continue;
        if (list.jobs_finished.load(cuda::memory_order_relaxed) <
            list.jobs_expected) {
            return list.list_id;
        }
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
        const uint32_t stuck = FirstStuckDynamicList(sb);
        if (stuck == kNoStalledList) continue;

        // A batch gathering rows another device still has to deliver cannot be
        // judged from here — no local counter will move until that arrival, and
        // "waiting for a peer" reads exactly like "wedged" locally.
        if (sb->dynamic_graph != nullptr &&
            (sb->dynamic_graph->flags & kInstanceAwaitsArrival) != 0u) continue;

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

}  // namespace tapid::graph
