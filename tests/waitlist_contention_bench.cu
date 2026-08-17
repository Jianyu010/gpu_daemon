// Issue #122 — WaitList MPSC contention microbench.
//
// Verifies the hypothesis that the per-ScoreBoard WaitList (a single JobQueue
// shared by 256 JobIssuer stamp threads as producers and 256 SBW threads as
// consumers) is contention-bound, and that sharding it across N_SHARDS queues
// recovers throughput. Stands alone — no daemon objects, no TAPID deps. Mirrors
// the exact queue layout and the exact enqueue/promote primitives from
// include/buffer_types.cuh and src/scheduler_daemons.cu so the absolute numbers
// are comparable to the real system.
//
// Models the proposed architecture from the sharded-WaitList + JobHandling
// Daemon RFC: 1 producer CTA (256 threads = JobIssuer stamp loop) + 1 consumer
// CTA (256 threads = the new dedicated JobHandling Daemon). The current design
// (promotion gated on SBW's detect+cleanup cycle) is NOT modeled here — this
// bench measures the queue-contention ceiling under continuous promotion. The
// latency benefit of decoupling promotion from SBW is measured separately on
// the real system via the `ready→promotion` trace interval (RFC §6).
//
// Usage:
//   make waitlist-contention-bench ARCH=sm_89
//   ./build/waitlist_contention_bench            # sweep N_SHARDS = 1,2,4,8,16,32,64,100
//   ./build/waitlist_contention_bench 32         # single N_SHARDS run
//   ./build/waitlist_contention_bench 1 32 100    # explicit list
//
// Output: one row per N_SHARDS with throughput, retry rate, scan-step count,
// promote-CAS-fail count. Compare the N_SHARDS=1 row (current design) against
// higher shard counts to see whether the hypothesis holds and where the curve
// flattens (which informs N_WAIT_SHARDS in the sharded-WaitList RFC).

#include <cuda/atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// Mirror of include/buffer_types.cuh Slot / JobQueue, minus the Job payload
// (the bench doesn't compute anything — it only measures queue contention).
struct SlotBench {
    uint32_t payload;
    cuda::atomic<uint32_t, cuda::thread_scope_device> ready{0};
};

// Per-shard counters (relaxed atomics — we're not ordering against the queue
// state, just counting events).
struct Counters {
    cuda::atomic<uint64_t, cuda::thread_scope_device> n_enqueue_ok{0};
    cuda::atomic<uint64_t, cuda::thread_scope_device> n_enqueue_retries{0};
    cuda::atomic<uint64_t, cuda::thread_scope_device> n_scan_steps{0};
    cuda::atomic<uint64_t, cuda::thread_scope_device> n_promote_ok{0};
    cuda::atomic<uint64_t, cuda::thread_scope_device> n_promote_cas_fail{0};
};

// One shard. Lives in unified memory so the host can write capacity/slots
// pointers directly and read counters back without explicit cudaMemcpy.
struct Shard {
    uint32_t capacity;
    SlotBench* slots;  // device-accessible (managed) pointer
    cuda::atomic<uint32_t, cuda::thread_scope_device> head{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> tail{0};
    cuda::atomic<uint32_t, cuda::thread_scope_device> count{0};
    Counters ctr;
};

// CAPACITY_TOTAL matches the production JOBQUEUE_CAPACITY (config.cuh:48) for
// the 1-shard case. For N_SHARDS > 1, per-shard capacity is CAPACITY_TOTAL /
// N_SHARDS so total queue memory is held roughly constant across runs (fairness
// vs the 1-shard baseline).
constexpr uint32_t CAPACITY_TOTAL = 1024;
constexpr uint32_t RUN_MS = 1000;
constexpr uint32_t N_THREADS = 256;  // matches N_THREADS_PER_WORKER (config.cuh:27)

// ---- Producer primitive: mirror of try_enqueue_waiting --------------------
// (src/scheduler_daemons.cu:266). Same fetch_add-on-tail + linear-scan-from-
// start + CAS-on-ready pattern. The only differences from production: no
// ScoreBoard bookkeeping (we're not tracking n_jobs_published) and no nanosleep
// (we want worst-case contention, not polite backoff).
__device__ bool try_enqueue_waiting_bench(Shard* wl, uint32_t payload) {
    if (wl->count.load(cuda::memory_order_acquire) >= wl->capacity) {
        wl->ctr.n_enqueue_retries.fetch_add(1, cuda::memory_order_relaxed);
        return false;
    }
    uint32_t start = wl->tail.fetch_add(1u, cuda::memory_order_acq_rel);
    for (uint32_t offset = 0; offset < wl->capacity; offset++) {
        wl->ctr.n_scan_steps.fetch_add(1, cuda::memory_order_relaxed);
        uint32_t slot = (start + offset) % wl->capacity;
        uint32_t expected = 0u;
        if (wl->slots[slot].ready.compare_exchange_strong(
                expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            wl->slots[slot].payload = payload;
            __threadfence();
            wl->count.fetch_add(1u, cuda::memory_order_release);
            wl->slots[slot].ready.store(1u, cuda::memory_order_release);
            wl->ctr.n_enqueue_ok.fetch_add(1, cuda::memory_order_relaxed);
            return true;
        }
    }
    wl->ctr.n_enqueue_retries.fetch_add(1, cuda::memory_order_relaxed);
    return false;
}

// ---- Consumer primitive: mirror of PromoteReadyWaitingJobs ----------------
// (src/scheduler_daemons.cu:3067). Same strided scan + CAS-on-ready (1->2) +
// free-slot pattern. The real SBW promotes to d_config.pq[target] after CAS;
// here we just free the slot (workers aren't being measured, only WaitList
// contention).
__device__ void promote_bench(Shard* wl, uint32_t linear_id, uint32_t stride) {
    for (uint32_t slot = linear_id; slot < wl->capacity; slot += stride) {
        if (wl->slots[slot].ready.load(cuda::memory_order_acquire) != 1u) continue;
        uint32_t expected = 1u;
        if (!wl->slots[slot].ready.compare_exchange_strong(
                expected, 2u, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            wl->ctr.n_promote_cas_fail.fetch_add(1, cuda::memory_order_relaxed);
            continue;
        }
        (void)wl->slots[slot].payload;  // would be the Job in the real path
        wl->count.fetch_sub(1u, cuda::memory_order_release);
        wl->slots[slot].ready.store(0u, cuda::memory_order_release);
        wl->ctr.n_promote_ok.fetch_add(1, cuda::memory_order_relaxed);
    }
}

// ---- Bench kernel: 2 CTAs in one launch — CTA 0 = producer, CTA 1 = consumer
// Matches the real system topology (JobIssuer + SBW are separate CTAs in the
// same persistent kernel launch, running concurrently on different SMs). The
// previous design launched producer and consumer as separate kernels on the
// same stream — CUDA executes same-stream kernels SEQUENTIALLY, so the
// consumer never started until the producer exited, which never happened
// until the stop flag flipped. Merging into one kernel with 2 CTAs fixes
// this: both CTAs run concurrently from the moment the kernel launches.
__global__ void waitlist_bench_kernel(Shard* shards, uint32_t n_shards,
                                      const cuda::atomic<uint32_t, cuda::thread_scope_device>* stop_flag) {
    const uint32_t role = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (role == 0) {
        // ---- Producer: 1 CTA, 256 threads, mimics JobIssuer stamp loop ----
        // Each thread stamps jobs in a tight loop, sharding by job_id %
        // n_shards so the 1-shard and N-shard runs differ ONLY in shard
        // fan-out. Runs until the stop flag flips (set by host after RUN_MS).
        uint32_t job_id = tid;
        while (stop_flag->load(cuda::memory_order_acquire) == 0) {
            uint32_t shard_idx = job_id % n_shards;
            // success or fail, advance to the next job_id (mimics the stamp
            // loop firing all stage-1+ tiles back-to-back without backing off)
            (void)try_enqueue_waiting_bench(&shards[shard_idx], job_id);
            job_id += N_THREADS;
        }
    } else if (role == 1) {
        // ---- Consumer: 1 CTA, 256 threads, mimics the promotion path --------
        // Models the proposed dedicated JobHandling Daemon (RFC §4): a CTA
        // whose only job is to scan WaitList shards and promote ready entries.
        // In the current design this role lives inside SBW and is gated on
        // SBW's detect+cleanup cycle; the microbench cannot easily model that
        // gating (it'd need the real cleanup logic), so it measures the
        // queue-contention ceiling under continuous promotion. The latency
        // benefit of decoupling promotion from SBW's cleanup cycle is measured
        // separately on the real system via the `ready→promotion` trace
        // interval (RFC §6).
        //
        // UNIFIED strided scan pattern for ALL n_shards values:
        //   shard_idx   = tid % n_shards
        //   linear_id   = tid / n_shards   (thread's index within its shard)
        //   stride      = ceil(N_THREADS / n_shards)
        // Thread T scans slots [linear_id, linear_id+stride, ...] in shard
        // shard_idx. For n_shards==1 this reduces to [tid, tid+256, ...]
        // (matches real SBW). For n_shards==100, each shard gets 2-3 threads
        // strided within its small capacity — no overlap, fair vs the
        // n_shards==1 baseline.
        const uint32_t stride = (N_THREADS + n_shards - 1) / n_shards;
        while (stop_flag->load(cuda::memory_order_acquire) == 0) {
            uint32_t shard_idx = tid % n_shards;
            uint32_t linear_id = tid / n_shards;
            promote_bench(&shards[shard_idx], linear_id, stride);
        }
    }
}

// ---- Host: allocate shards, launch kernels, wait, read counters, print ----
int run_one(uint32_t n_shards) {
    if (n_shards == 0 || n_shards > 256) {
        fprintf(stderr, "n_shards must be in [1, 256] (got %u)\n", n_shards);
        return 1;
    }
    uint32_t per_shard_cap = CAPACITY_TOTAL / n_shards;
    if (per_shard_cap < 4) per_shard_cap = 4;  // floor; tiny shards still need a few slots

    // Allocate shards in unified memory so the host can write capacity/slots
    // and read counters back without explicit cudaMemcpy round-trips.
    Shard* shards = nullptr;
    if (cudaMallocManaged(&shards, n_shards * sizeof(Shard)) != cudaSuccess) {
        fprintf(stderr, "cudaMallocManaged(shards) failed for n_shards=%u\n", n_shards);
        return 1;
    }
    std::memset(shards, 0, n_shards * sizeof(Shard));  // zero head/tail/count/ctr

    // Per-shard slot arrays (also managed so device reads/writes see host
    // initialization without explicit copies).
    std::vector<SlotBench*> slot_arrays(n_shards);
    for (uint32_t i = 0; i < n_shards; i++) {
        if (cudaMallocManaged(&slot_arrays[i], per_shard_cap * sizeof(SlotBench)) != cudaSuccess) {
            fprintf(stderr, "cudaMallocManaged(slots[%u]) failed\n", i);
            return 1;
        }
        std::memset(slot_arrays[i], 0, per_shard_cap * sizeof(SlotBench));
        shards[i].capacity = per_shard_cap;
        shards[i].slots = slot_arrays[i];
    }
    // Ensure host writes (capacity, slots pointers, zeroed counters) are
    // visible to the device before launch.
    cudaDeviceSynchronize();

    // Stop flag (managed; device reads, host writes after RUN_MS).
    cuda::atomic<uint32_t, cuda::thread_scope_device>* stop_flag = nullptr;
    cudaMallocManaged(&stop_flag, sizeof(cuda::atomic<uint32_t, cuda::thread_scope_device>));
    stop_flag->store(0u, cuda::memory_order_relaxed);
    cudaDeviceSynchronize();

    // Launch 1 kernel with 2 CTAs (producer + consumer), each with N_THREADS
    // threads. Matching the real system topology (JobIssuer + SBW are separate
    // CTAs in the same persistent kernel launch — they MUST run concurrently
    // or the bench only measures the producer filling the queue then spinning).
    // In the real system these are 2 of the 8 daemon CTAs (post-Proposal B);
    // the other 6 (4 coord + JobIssuer + SBW) and the worker pool aren't
    // measured here — we're isolating WaitList contention, not SM
    // oversubscription (which ISSUE122_LATENCY_REPORT.md §4.3 covers
    // separately).
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    waitlist_bench_kernel<<<2, N_THREADS, 0, stream>>>(shards, n_shards, stop_flag);

    auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(RUN_MS));
    stop_flag->store(1u, cuda::memory_order_release);
    cudaStreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();

    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    // Aggregate counters across shards (host reads managed memory directly).
    uint64_t enq_ok = 0, enq_ret = 0, scan = 0, prom_ok = 0, prom_fail = 0;
    for (uint32_t i = 0; i < n_shards; i++) {
        enq_ok += shards[i].ctr.n_enqueue_ok.load(cuda::memory_order_relaxed);
        enq_ret += shards[i].ctr.n_enqueue_retries.load(cuda::memory_order_relaxed);
        scan += shards[i].ctr.n_scan_steps.load(cuda::memory_order_relaxed);
        prom_ok += shards[i].ctr.n_promote_ok.load(cuda::memory_order_relaxed);
        prom_fail += shards[i].ctr.n_promote_cas_fail.load(cuda::memory_order_relaxed);
    }

    double enq_rate = enq_ok / wall_s;
    double prom_rate = prom_ok / wall_s;
    double retry_per_enq = enq_ok > 0 ? (double)enq_ret / (double)enq_ok : 0.0;
    double scan_per_enq = enq_ok > 0 ? (double)scan / (double)enq_ok : 0.0;
    double prom_fail_per_prom = prom_ok > 0 ? (double)prom_fail / (double)prom_ok : 0.0;

    printf("| %4u | %10u | %10.0f | %10.0f | %10.2f | %10.2f | %10.2f | %10llu | %10llu | %10llu | %10llu | %10llu |\n",
           n_shards, per_shard_cap, enq_rate, prom_rate, retry_per_enq, scan_per_enq,
           prom_fail_per_prom,
           (unsigned long long)enq_ok, (unsigned long long)enq_ret, (unsigned long long)scan,
           (unsigned long long)prom_ok, (unsigned long long)prom_fail);

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(stop_flag);
    for (uint32_t i = 0; i < n_shards; i++) cudaFree(slot_arrays[i]);
    cudaFree(shards);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // Default sweep: powers of 2 + N_WORKERS_PER_DEVICE (100).
    std::vector<uint32_t> shards_to_run = {1, 2, 4, 8, 16, 32, 64, 100};
    if (argc > 1) {
        shards_to_run.clear();
        for (int a = 1; a < argc; a++) {
            shards_to_run.push_back((uint32_t)std::atoi(argv[a]));
        }
    }

    // Warmup the GPU (skip first-run clock jitter).
    cudaError_t werr = cudaDeviceSynchronize();
    if (werr != cudaSuccess) {
        fprintf(stderr, "CUDA not available: %s\n", cudaGetErrorString(werr));
        return 1;
    }

    printf("# Issue #122 WaitList contention microbench\n");
    printf("# N_THREADS=%u (per CTA), 1 producer CTA + 1 consumer CTA, RUN_MS=%u, CAPACITY_TOTAL=%u\n",
           N_THREADS, RUN_MS, CAPACITY_TOTAL);
    printf("# per-shard capacity = CAPACITY_TOTAL / n_shards (total queue memory held ~constant)\n");
    printf("#\n");
    printf("# | shards | cap/shard | enq_rate/s | prom_rate/s | retry/enq | scan/enq | promfail/prom | enq_ok | enq_ret | scan | prom_ok | prom_fail |\n");
    printf("# |-------:|----------:|-----------:|------------:|----------:|---------:|---------------:|-------:|--------:|-----:|--------:|---------:|\n");

    for (uint32_t s : shards_to_run) {
        run_one(s);
    }
    return 0;
}
