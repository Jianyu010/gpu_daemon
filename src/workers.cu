#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"
#include "sop_registry.cuh"   // WorkerDescFor descriptor metadata

extern __constant__ DeviceConfig d_config;

__device__ bool ShouldRun()
{
    return d_config.stop_flag->load(cuda::memory_order_acquire) == 0;
}

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (ShouldRun() && n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_relaxed);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (head >= tail) {
            n_retry++;
            __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            continue;
        }
        uint32_t slot = head % jq->capacity;

        Slot &temp = jq->slots[slot];
        __threadfence();

        if (jq->head.compare_exchange_strong(head, head + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            while (ShouldRun() && temp.ready.load(cuda::memory_order_acquire) == 0) {
                __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
            }
            if (!ShouldRun()) return false;
            j = temp.job;
            jq->count.fetch_sub(1u, cuda::memory_order_release);
            temp.ready.store(0u, cuda::memory_order_release);
            __threadfence();
            return true;
        }
        n_retry++;
    }
    return false;
}

__device__ bool try_dequeue_once(JobQueue* jq, Job& j)
{
    uint32_t head = jq->head.load(cuda::memory_order_relaxed);
    uint32_t tail = jq->tail.load(cuda::memory_order_acquire);
    if (head >= tail) {
        return false;
    }

    uint32_t slot = head % jq->capacity;
    Slot &temp = jq->slots[slot];
    if (temp.ready.load(cuda::memory_order_acquire) == 0) {
        return false;
    }

    if (jq->head.compare_exchange_strong(head, head + 1,
        cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
        while (ShouldRun() && temp.ready.load(cuda::memory_order_acquire) == 0) {
            __nanosleep(d_config.rt_cfg->nanosleep_slot_wait_ns);
        }
        if (!ShouldRun()) return false;
        j = temp.job;
        jq->count.fetch_sub(1u, cuda::memory_order_release);
        temp.ready.store(0u, cuda::memory_order_release);
        __threadfence();
        return true;
    }
    return false;
}

__device__ void MarkJobFinished(const Job& job)
{
    ScoreBoard* sb = job.sb;
    const uint32_t stage = job.stage_idx;
    const uint32_t tile_id = job.job_id;
    const uint32_t row = job.output_row_beg / ROW_DIM_PER_BLOCK;
    const uint32_t col = job.output_col_beg / COL_DIM_PER_BLOCK;
    const uint32_t word = tile_id / 32u;
    const uint32_t mask = 1u << (tile_id % 32u);

    sb->stage_tile_done[stage][word].fetch_or(mask, cuda::memory_order_release);
    sb->stage_row_finished[stage][row].fetch_add(1u, cuda::memory_order_release);
    sb->stage_col_finished[stage][col].fetch_add(1u, cuda::memory_order_release);
    sb->stage_jobs_finished[stage].fetch_add(1u, cuda::memory_order_release);
    sb->n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
}

// Step 4: semantic expert lookup left the worker — JobIssuer resolves weights
// via ResolveExpertWeightById (src/scheduler_daemons.cu) and stamps Job.wt[].
__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ bool s_dequeued;
    // Untyped: the wrapper carries a weight ADDRESS, it does not read weights (#71).
    __shared__ void* expert_head;
    __shared__ uint32_t s_swap_slot;

    while (ShouldRun()) {
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_FETCHING_JOB, cuda::memory_order_release);
            s_dequeued = false;
            // Asymmetric drain (G4): PromotionQueue gets priority. Check pq first
            // every outer-loop iteration; jq only runs when pq was empty. Outer
            // loop returns here before the next jq pop, so promoted jobs drain
            // to completion before stage-0 work advances.
            if (try_dequeue_once(d_config.pq[worker_id], s_j)) {
                s_dequeued = true;
            } else {
                s_dequeued = try_dequeue_once(d_config.jq[worker_id], s_j);
            }
            if (!s_dequeued) {
                __nanosleep(d_config.rt_cfg->nanosleep_poll_delay_ns);
            }
            if (s_dequeued) {
                // Step 4: operands are pre-stamped by JobIssuer/JobDecoder. The
                // worker wrapper materializes TileCtx and invokes bodies; it never
                // performs semantic expert-map lookup.
                expert_head = (s_j.n_wt > 0u)
                                  ? const_cast<void*>(static_cast<const void*>(s_j.wt[0]))
                                  : nullptr;
                s_swap_slot = s_j.weight_swap_slot;
                if (s_j.n_wt > 0u && expert_head == nullptr) {
                    printf("[gpu%u worker%u] WorkerOP weight not available for func %u expert %u\n",
                        d_config.self_device_id, worker_id, (uint32_t)s_j.func_type, s_j.expert);
                    s_dequeued = false;
                }
            }
        }

        __syncthreads();
        if (!s_dequeued) continue;

        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_FETCHED, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 1;
            __threadfence();
        }
        bool job_done = WorkerDispatch(s_j.func_type, &s_j, expert_head, t);
        if (!__syncthreads_and(job_done)) {
            if (t.linear_id == 0) {
                (*d_config.wsb)[worker_id].status.store(W_ERROR, cuda::memory_order_release);
                (*d_config.wsb)[worker_id].return_code.store(W_FAILED_TO_FINISH_A_JOB, cuda::memory_order_release);
                s_j.sb->active_workers[worker_id] = 0;
            }
            return;
        }
        __syncthreads();
        if (t.linear_id == 0) {
            // Step 4.5 (#30): a WriteRemote job's payload/sidecar stores went to PEER
            // memory. Make them system-visible BEFORE completion accounting, so the SBW's
            // acquire of n_jobs_finished + its own system fence orders the remote B_READY
            // flip after every routed row has landed.
            // 5a substrate pull-forward (2026-07-07): a LocalScatter job's per-key stores
            // went to a LOCAL slab at per-key offsets (the regroup). Same store+fence
            // discipline as FencedPeerStore — system-fence before completion so the
            // scattered rows are visible before the SBW B_READY flip (a later remote
            // reader via P2P, or a local next stage, sees a consistent scatter).
            if (s_j.out_mode == OutMode::WriteRemote ||
                s_j.out_mode == OutMode::LocalScatter) {
                __threadfence_system();
            }
            (*d_config.wsb)[worker_id].status.store(W_JOB_DONE, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 0;
            MarkJobFinished(s_j);
            (*d_config.wsb)[worker_id].heartbeat.fetch_add(1u, cuda::memory_order_release);
            if (s_swap_slot != JOB_WEIGHT_SWAP_NONE) {
                d_config.local_sem->slots[s_swap_slot].n_act_job
                    .fetch_sub(1u, cuda::memory_order_release);
            }
        }
        __syncthreads();
    }
    if (t.linear_id == 0) {
        (*d_config.wsb)[worker_id].status.store(W_RETURNED, cuda::memory_order_release);
        (*d_config.wsb)[worker_id].return_code.store(W_END_BY_STOP_FLAG, cuda::memory_order_release);
    }
}
