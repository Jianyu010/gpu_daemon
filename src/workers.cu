#include "auxiliary.cuh"
#include "device_config.cuh"
#include "workers.cuh"

extern __constant__ DeviceConfig d_config;

__device__ bool try_dequeue(JobQueue* jq, Job& j, uint64_t retry_limit)
{
	uint32_t head, tail;
    uint32_t n_retry = 0;
    while (n_retry <= retry_limit) {
        head = jq->head.load(cuda::memory_order_relaxed);
        tail = jq->tail.load(cuda::memory_order_acquire);
        if (head >= tail) {
            n_retry++;
            __nanosleep(NANOSLEEP_POLL_DELAY_NS);
            continue; // head == tail, no new job
        }
        uint32_t slot = head % jq->capacity;

        Slot &temp = jq->slots[slot];
        __threadfence();

        if (jq->head.compare_exchange_strong(head, head + 1,
            cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
            while (temp.ready.load(cuda::memory_order_acquire) == 0) {
                // slot acquired but job not ready by daemon yet
                __nanosleep(NANOSLEEP_SLOT_WAIT_NS);
            }
            j = temp.job;
            jq->count.fetch_sub(1u, cuda::memory_order_release);
            temp.ready.store(0u, cuda::memory_order_release);
            __threadfence();
            return true;
        }
        n_retry++;
        // else repeat until the job is queued. 
    }
    return false;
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

__device__ bool GEMMCompute(
    Job* job,
    float* expert_head,  
    const ThreadLayout& t
) {
    const uint32_t thread_row = t.y;  // 0-15
    const uint32_t thread_col = t.x;  // 0-15
    
    const uint32_t row_beg = thread_row * ROW_DIM_PER_THREAD;  // 0, 8, 16, ..., 120
    const uint32_t col_beg = thread_col * COL_DIM_PER_THREAD;  // 0, 8, 16, ..., 120
    
    const uint32_t tile_row_offset = job->output_row_beg;
    const uint32_t tile_col_offset = job->output_col_beg;
    
    const uint32_t tile_height = job->output_row_end - job->output_row_beg;
    const uint32_t tile_width = job->output_col_end - job->output_col_beg;
    
    for (int i = 0; i < GEMM_DUMMY_SLEEP_ITERS; i++) {
        __nanosleep(NANOSLEEP_1S_NS);
        __threadfence_block();
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROW_DIM_PER_THREAD; r++) {
        const uint32_t local_row = row_beg + r;
        
        if (local_row >= tile_height) continue;
        
        const uint32_t global_row = tile_row_offset + local_row;
        
        #pragma unroll
        for (uint32_t c = 0; c < COL_DIM_PER_THREAD; c++) {
            const uint32_t local_col = col_beg + c;
            
            if (local_col >= tile_width) continue;
            
            const uint32_t global_col = tile_col_offset + local_col;
            
            const size_t idx = global_row * EXPERT_DIM_1 + global_col;
            
            const float input_val = job->input[idx];
            const float expert_val = expert_head[idx];
            job->output[idx] = input_val + expert_val;
        }
    }

    return true;
}

__device__ void PersistentCore(uint32_t worker_id)
{
    (*d_config.wsb)[worker_id].status.store(W_INITIALIZED, cuda::memory_order_release);
    const ThreadLayout t = LinearThreadLayout();
    __shared__ Job s_j;
    __shared__ bool s_dequeued;
    __shared__ float* expert_head;
    __shared__ uint32_t s_swap_slot;

    while (d_config.stop_flag->load(cuda::memory_order_acquire) == 0) {
        // thread 0 does orchestration; all threads participate in computation
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_FETCHING_JOB, cuda::memory_order_release);
            s_dequeued = try_dequeue(d_config.jq[worker_id], s_j, OMNI_RETRY_LIMIT);
            if (s_dequeued) {
                uint32_t found_swap_slot = UINT32_MAX;
                expert_head = FindExpertById(s_j.expert, d_config.local_eml, &found_swap_slot);
                if (expert_head == nullptr) {
                    // could not find the expert — job sent to wrong device; skip
                    printf("[gpu%u worker%u] expert %u not found in local/swap map — job skipped\n",
                        d_config.self_device_id, worker_id, s_j.expert);
                    s_dequeued = false;
                } else {
                    s_swap_slot = found_swap_slot;
                }
            }
        }

        __syncthreads();
        if (!s_dequeued) continue;

        // got a job, compute
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_FETCHED, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 1;
            __threadfence();
        }
        bool job_done = GEMMCompute(&s_j, expert_head, t);
        if (!__syncthreads_and(job_done)) {
            if (t.linear_id == 0) {
                (*d_config.wsb)[worker_id].status.store(W_ERROR, cuda::memory_order_release);
                (*d_config.wsb)[worker_id].return_code.store(W_FAILED_TO_FINISH_A_JOB, cuda::memory_order_release);
                s_j.sb->active_workers[worker_id] = 0;
            }
            return;
        }
        __syncthreads();
        // job done
        if (t.linear_id == 0) {
            (*d_config.wsb)[worker_id].status.store(W_JOB_DONE, cuda::memory_order_release);
            s_j.sb->active_workers[worker_id] = 0;
            s_j.sb->n_jobs_finished.fetch_add(1u, cuda::memory_order_release);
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
