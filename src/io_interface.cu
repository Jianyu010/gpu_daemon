// io_interface.cu — Phase 2.5 real I/O interface
//
// Implements the data path between external callers and the GPU pipeline:
//   SubmitToken → FeedRequest queue → DataFeeder thread → FeedToken → DrainTokenQueue → TokenInBuffer
//   TokenOutBuffer → MonitorAndMoveDataToHost → MoveDataToHost → ResultStore → FetchResult
//
// Self-test path: StartSelfTest() spawns a producer thread that calls SubmitToken with
// TEST_INPUT_VALUE data, exercising the full new path. CompareResults is a test utility.

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

#include "config.cuh"
#include "data_substrate.cuh"
#include "device_agent.cuh"
#include "host_scheduler.cuh"
#include "result_store.cuh"

// ============================================================
// ResultStore
// ============================================================

void ResultStore::Put(uint64_t request_id, std::vector<float> result,
                      std::vector<TokenId> token_ids)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        store_[request_id] = Entry{std::move(result), std::move(token_ids)};
    }
    cv_.notify_all();
}

std::vector<float> ResultStore::Fetch(uint64_t request_id,
                                      std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lk(mu_);
    bool ok = cv_.wait_for(lk, timeout, [&] {
        return store_.count(request_id) != 0;
    });
    if (!ok) return {};
    std::vector<float> result = std::move(store_.at(request_id).payload);
    store_.erase(request_id);
    return result;
}

bool ResultStore::FetchWithTokenIds(uint64_t request_id,
                                    std::chrono::milliseconds timeout,
                                    std::vector<float>& payload,
                                    std::vector<TokenId>& token_ids)
{
    std::unique_lock<std::mutex> lk(mu_);
    bool ok = cv_.wait_for(lk, timeout, [&] {
        return store_.count(request_id) != 0;
    });
    if (!ok) return false;
    Entry e = std::move(store_.at(request_id));
    store_.erase(request_id);
    payload   = std::move(e.payload);
    token_ids = std::move(e.token_ids);
    return true;
}

// ============================================================
// DeviceAgent — input path
// ============================================================

void DeviceAgent::FeedToken(uint64_t request_id, const float* h_data,
                            size_t n_elements, uint32_t expert_hint, uint32_t n_rows)
{
    std::unique_lock<std::mutex> lock(token_queue_mutex_);
    token_queue_cv_.wait(lock, [this] {
        return token_queue_.size() < N_TOKEN_BUFFER || feed_stop_;
    });
    if (feed_stop_) return;
    token_queue_.push({request_id,
                       std::vector<float>(h_data, h_data + n_elements),
                       expert_hint,
                       n_rows});
    token_queue_cv_.notify_one();
}

bool DeviceAgent::HasUnissuedInput() const
{
    {
        std::lock_guard<std::mutex> lock(token_queue_mutex_);
        if (!token_queue_.empty() || move_in_inflight_) {
            return true;
        }
    }

    for (auto& ti : h_tib_) {
        BufferStatus status = ti->status.load(cuda::memory_order_acquire);
        if (status == B_READY || status == B_FILLING) {
            return true;
        }
    }
    return false;
}

void DeviceAgent::DrainTokenQueue()
{
    cudaSetDevice(gpu_);
    while (true) {
        std::unique_lock<std::mutex> lock(token_queue_mutex_);
        // Issue #48: wake periodically even when idle. The ExpertShare retract clears the
        // provider's router-map entry BEFORE it drains, so no new tokens arrive to carry the
        // drain ack; if the queue is empty when drain_sig fires we must still ack, or the
        // retract wedges at CR_STALED forever.
        token_queue_cv_.wait_for(lock, std::chrono::milliseconds(5), [this] {
            return !token_queue_.empty() || feed_stop_;
        });
        // Ack any pending drain signal regardless of queue state: flush queued tokens for the
        // draining expert (a no-op if none) and confirm. Same flush+ack as check_drain(), but
        // reachable while the queue is idle.
        {
            bool acked_any = false;
            for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; e++) {
                if (h_drain_sig_->expert_drain[e].load(cuda::memory_order_acquire) != 1u) continue;
                std::queue<TokenBatchRequest> kept;
                while (!token_queue_.empty()) {
                    if (token_queue_.front().expert_hint != e)
                        kept.push(std::move(token_queue_.front()));
                    token_queue_.pop();
                }
                token_queue_ = std::move(kept);
                h_drain_sig_->expert_drain[e].store(2u, cuda::memory_order_release);
                acked_any = true;
            }
            if (acked_any) token_queue_cv_.notify_all();
        }
        if (feed_stop_ && token_queue_.empty()) break;
        if (token_queue_.empty()) continue;   // woke for a drain/timeout; nothing to process
        TokenBatchRequest req = std::move(token_queue_.front());
        token_queue_.pop();
        move_in_inflight_ = true;
        token_queue_cv_.notify_all();
        lock.unlock();

        auto check_drain = [&]() -> bool {
            if (h_drain_sig_->expert_drain[req.expert_hint]
                    .load(cuda::memory_order_acquire) != 1u)
                return false;
            {
                std::unique_lock<std::mutex> lk(token_queue_mutex_);
                std::queue<TokenBatchRequest> kept;
                while (!token_queue_.empty()) {
                    if (token_queue_.front().expert_hint != req.expert_hint)
                        kept.push(std::move(token_queue_.front()));
                    token_queue_.pop();
                }
                token_queue_ = std::move(kept);
                token_queue_cv_.notify_all();
            }
            h_drain_sig_->expert_drain[req.expert_hint]
                .store(2u, cuda::memory_order_release);
            return true;
        };

        if (check_drain()) {
            std::lock_guard<std::mutex> done_lock(token_queue_mutex_);
            move_in_inflight_ = false;
            token_queue_cv_.notify_all();
            continue;
        }

        bool discarded = false;
        while (!feed_stop_ && !discarded) {
            if (check_drain()) { discarded = true; break; }
            bool found = false;
            for (auto& ti : h_tib_) {
                BufferStatus expected = B_CLEANED;
                if (ti->status.compare_exchange_strong(expected, B_FILLING,   // R7: CAS claim (was load+store)
                        cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
                    cudaMemcpy(ti->matrix, req.data.data(),
                               req.data.size() * sizeof(float),
                               cudaMemcpyHostToDevice);
                    ti->epoch_id    = 0;
                    // Issue #28: honor the submitted logical row count (variable-size
                    // sequences); 0 keeps the legacy full-block shape.
                    ti->token_row_n = (req.n_rows != 0u && req.n_rows <= (uint32_t)EXPERT_DIM_0)
                                          ? req.n_rows : (uint32_t)EXPERT_DIM_0;
                    ti->token_col_n = N_TOKEN_BUFFER;
                    ti->expert_id   = req.expert_hint;
                    ti->request_id  = req.request_id;
                    // Step 2: stamp the program entry pc onto the admitted terminal-input block.
                    // Reads the host-side active-entry cache (set by set_program after all-device ack).
                    // INVALID_PC (no program loaded) → block stays on the pipeline/Legacy path.
                    ti->pc          = ActiveProgramEntryPc();
                    // R7: stamp per-row token identity at model ingest (D1.8). seq_id from the request id
                    //   (one sequence per terminal block today); pos = row index. The token_id arena is
                    //   device HBM, so stage on host + copy. n_rows_meta was set at allocation.
                    if (ti->token_id) {
                        std::vector<TokenId> stage(ti->token_row_n);
                        for (uint32_t r = 0; r < ti->token_row_n; ++r) {
                            stage[r].seq_id   = (uint64_t)req.request_id;
                            stage[r].pos      = r;
                            // D1.8/#34: rows this sequence contributes in this window —
                            // the per-sequence re-gather gate unit.
                            stage[r].seq_rows = ti->token_row_n;
                        }
                        cudaMemcpy(ti->token_id, stage.data(),
                                   (size_t)ti->token_row_n * sizeof(TokenId), cudaMemcpyHostToDevice);
                    }
                    ti->status.store(B_READY, cuda::memory_order_release);
                    found = true;
                    break;
                }
            }
            if (found) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
        }
        {
            std::lock_guard<std::mutex> done_lock(token_queue_mutex_);
            move_in_inflight_ = false;
        }
        token_queue_cv_.notify_all();
    }
}

// ============================================================
// DeviceAgent — output path
// ============================================================

void DeviceAgent::MonitorAndMoveDataToHost()
{
    while ((*h_stopFlag_).load(cuda::memory_order_relaxed) == 0) {
        for (auto& this_to : h_tob_) {
            if (this_to->status.load(cuda::memory_order_acquire) == B_READY) {
                this_to->status.store(B_INUSE, cuda::memory_order_release);
                // Issue #29: read the terminal TokenId sidecar FIRST so the single Put
                // publishes payload + witness atomically (no fetcher wake-up window).
                std::vector<TokenId> ids;
                if (this_to->token_id != nullptr) {
                    const uint32_t n = std::min(this_to->token_row_n, this_to->n_rows_meta);
                    if (n > 0u) {
                        ids.resize(n);
                        cudaMemcpy(ids.data(), this_to->token_id, (size_t)n * sizeof(TokenId),
                                   cudaMemcpyDeviceToHost);
                        cudaMemset(this_to->token_id, 0, (size_t)n * sizeof(TokenId));
                    }
                }
                // Host results are FP32 (issue #71): the fetch path hands back
                // std::vector<float>. Checked rather than assumed -- a terminal block
                // that somehow held BF16 would otherwise be reinterpreted as float
                // and returned to the client as noise.
                if (this_to->dtype != DType::F32) {
                    printf("[gpu%d] terminal-out block holds dtype %u; host results are FP32\n",
                           gpu_, (unsigned)this_to->dtype);
                } else {
                    MoveDataToHost(static_cast<float*>(this_to->matrix), BUFFER_SIZE,
                                   this_to->request_id, std::move(ids));
                }
                SubstrateReleaseToCleaned(this_to);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }
}

void DeviceAgent::MoveDataToHost(float* src, size_t buf_size, uint64_t request_id,
                                 std::vector<TokenId> token_ids)
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    std::vector<float> result(n_elements);
    cudaMemcpy(result.data(), src, n_elements * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemset(src, 0, buf_size);   // recycle before Put — buffer safe to reuse

    if (result_store_) {
        result_store_->Put(request_id, std::move(result), std::move(token_ids));
    }
}

// ============================================================
// DeviceAgent — test utility
// ============================================================

static bool FloatEquals(float a, float b, float epsilon = FLOAT_CMP_EPSILON)
{
    return std::fabs(a - b) < epsilon;
}

void DeviceAgent::CompareResults(const float* data, float target, size_t n)
{
    int errors = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = std::fabs(data[i] - target);
        if (diff > max_diff) max_diff = diff;
        if (!FloatEquals(data[i], target)) {
            if (errors < DEBUG_MAX_ERROR_PRINT) {
                std::cerr << "Error at [" << i << "]: got " << data[i]
                          << ", expected " << target << " (diff=" << diff << ")\n";
            }
            errors++;
        }
    }
    printf("[GPU %d] %s: %zu/%zu correct, max_diff=%.6f\n",
           gpu_,
           errors == 0 ? "✅ PASS" : "❌ FAIL",
           n - errors, n, max_diff);
}

// ============================================================
// HostScheduler — feeder thread (always active after LaunchAll)
// ============================================================

void HostScheduler::StartFeederThread()
{
    feeder_stop_ = false;
    feeder_thread_ = std::thread([this]() {
        while (true) {
            std::unique_lock<std::mutex> lk(feeder_mutex_);
            feeder_cv_.wait(lk, [this] {
                return !feeder_queue_.empty() || feeder_stop_;
            });
            if (feeder_stop_ && feeder_queue_.empty()) break;
            FeedRequest req = std::move(feeder_queue_.front());
            feeder_queue_.pop();
            feeder_inflight_ = true;
            lk.unlock();
            RouteToDevice(req.request_id, req.data.data(), req.data.size(), req.expert_hint,
                          req.n_rows);
            lk.lock();
            feeder_inflight_ = false;
            lk.unlock();
            feeder_cv_.notify_all();
        }
    });
}

void HostScheduler::RouteToDevice(uint64_t request_id, const float* data,
                                  size_t n_elements, uint32_t expert_hint, uint32_t n_rows)
{
    int eligible[MAX_DEVICES];
    int n_eligible = 0;
    for (int d = 0; d < (int)active_device_count_; d++) {
        if (h_router_map_->expert_to_devices[expert_hint][d])
            eligible[n_eligible++] = d;
    }
    if (n_eligible == 0) return;

    int target = eligible[0];
    size_t min_q = agents_[eligible[0]]->TokenQueueSize();
    for (int j = 1; j < n_eligible; j++) {
        size_t q = agents_[eligible[j]]->TokenQueueSize();
        if (q < min_q) { min_q = q; target = eligible[j]; }
    }
    agents_[target]->FeedToken(request_id, data, n_elements, expert_hint, n_rows);
}

// ============================================================
// HostScheduler — public I/O API
// ============================================================

void HostScheduler::SubmitToken(uint64_t request_id, const float* data,
                                size_t n_elements, uint32_t expert_hint,
                                uint32_t n_rows)
{
    // Warn ONCE if work arrives before anyone bound a weight pool. Without this
    // the only signal is the device-side "expert %u not found" printf, which
    // JobDecoder emits per job — a firehose that buries the actual cause.
    // Deliberately not a rejection: an unfed daemon stays runnable.
    // The relaxed load short-circuits before IsExpertPoolBound() walks the agent
    // array, so the steady-state cost is one atomic read.
    static std::atomic<bool> unbound_warned{false};
    if (!unbound_warned.load(std::memory_order_relaxed) && !IsExpertPoolBound() &&
        !unbound_warned.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr,
                "[Scheduler] WARNING: token submitted while the expert weight pool is "
                "UNBOUND. Jobs will fail weight resolution until a client calls "
                "BindExpertPool (or set TAPID_SYNTHETIC_EXPERTS=1 for a synthetic pool).\n");
    }

    {
        std::unique_lock<std::mutex> admission_lock(admission_mutex_);
        admission_cv_.wait(admission_lock, [this] {
            return !input_admission_blocked_;
        });
    }

    FeedRequest req{request_id,
                    std::vector<float>(data, data + n_elements),
                    expert_hint,
                    n_rows};
    {
        std::lock_guard<std::mutex> lk(feeder_mutex_);
        feeder_queue_.push(std::move(req));
    }
    feeder_cv_.notify_one();
}

std::vector<float> HostScheduler::FetchResult(uint64_t request_id,
                                               std::chrono::milliseconds timeout)
{
    return result_store_.Fetch(request_id, timeout);
}

bool HostScheduler::FetchResultWithTokenIds(uint64_t request_id,
                                            std::vector<float>& payload,
                                            std::vector<TokenId>& token_ids,
                                            std::chrono::milliseconds timeout)
{
    return result_store_.FetchWithTokenIds(request_id, timeout, payload, token_ids);
}

// ============================================================
// HostScheduler — self-test mode
// ============================================================

void HostScheduler::StartSelfTest()
{
    const size_t n_elements = N_TOKEN_BUFFER * EXPERT_DIM_0;
    constexpr uint32_t hot_expert = 1u;

    static constexpr int FEED_BATCH_SIZE       = 3;
    static constexpr int FEED_BATCH_SLEEP_MS   = 50;
    static constexpr int FEED_LONG_PAUSE_EVERY = 30;
    static constexpr int FEED_LONG_PAUSE_MS    = 500;

    printf("[SelfTest] started for expert %u\n", hot_expert);

    self_test_thread_ = std::thread([this, n_elements, hot_expert]() {
        std::vector<float> feed_data(n_elements, TEST_INPUT_VALUE);
        uint32_t batch_count = 0;

        while (!IsAllStopped()) {
            for (int i = 0; i < FEED_BATCH_SIZE && !IsAllStopped(); i++) {
                uint64_t id = next_auto_id_.fetch_add(1, std::memory_order_relaxed);
                SubmitToken(id, feed_data.data(), n_elements, hot_expert);
            }
            batch_count++;
            if (batch_count % FEED_LONG_PAUSE_EVERY == 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_LONG_PAUSE_MS));
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_BATCH_SLEEP_MS));
        }
    });
}
