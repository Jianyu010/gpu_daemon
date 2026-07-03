#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"
#include "sop_registry.cuh"   // Step 3/4 skeleton: WorkerDescFor (descriptor-guarded weight resolve)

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

__device__ float* FindExpertById(const uint32_t expert_id, const ExpertMapLocal* em,
                                   uint32_t* out_swap_slot)
{
    *out_swap_slot = UINT32_MAX;
    // Primary: local expert map
    #pragma unroll
    for (int i = 0; i < N_LOCAL_EXPERT_PER_DEVICE; i++) {
        if (em->ids[i] == expert_id) {
            return em->matrices + em->offsets[i];
        }
    }
    // Fallback: swap expert map (weights loaded by provider daemon via host DMA)
    SwapExpertMap* sem = d_config.local_sem;
    for (int i = 0; i < (int)N_MAX_SWAP_EXPERT; i++) {
        if (sem->slots[i].status.load(cuda::memory_order_acquire) == SE_ACTIVE
                && sem->slots[i].id == expert_id) {
            sem->slots[i].n_act_job.fetch_add(1u, cuda::memory_order_relaxed);
            *out_swap_slot = (uint32_t)i;
            return (float*)((char*)sem->matrices + sem->slots[i].offset);
        }
    }
    return nullptr;
}

__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ bool s_dequeued;
    __shared__ float* expert_head;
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
                // Step-4 skeleton: descriptor-guarded weight resolve. An op whose
                // registered KernelDescriptor declares n_weights == 0 never touches the
                // expert map (its operands are fully pre-stamped on the Job). Ops with
                // weights — and ops with no registered descriptor (registry not
                // initialized / legacy binaries) — keep the exact legacy resolve path.
                // Full JobDecoder-side ResolveWeight migration is Step-4 work.
                WorkerDescLookup dl = WorkerDescFor(s_j.func_type);
                if (dl.available && dl.desc->n_weights == 0u) {
                    expert_head = nullptr;
                    s_swap_slot = UINT32_MAX;
                } else {
                    uint32_t found_swap_slot = UINT32_MAX;
                    expert_head = FindExpertById(s_j.expert, d_config.local_eml, &found_swap_slot);
                    if (expert_head == nullptr) {
                        printf("[gpu%u worker%u] expert %u not found in local/swap map — job skipped\n",
                            d_config.self_device_id, worker_id, s_j.expert);
                        s_dequeued = false;
                    } else {
                        s_swap_slot = found_swap_slot;
                    }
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
            (*d_config.wsb)[worker_id].status.store(W_JOB_DONE, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 0;
            MarkJobFinished(s_j);
            (*d_config.wsb)[worker_id].heartbeat.fetch_add(1u, cuda::memory_order_release);
            if (s_swap_slot != UINT32_MAX) {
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
