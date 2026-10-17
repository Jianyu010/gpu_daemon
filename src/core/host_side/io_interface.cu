// io_interface.cu — Phase 2.5 real I/O interface
//
// Implements the data path between external callers and the GPU pipeline:
//   SubmitToken → FeedRequest queue → DataFeeder thread → FeedToken → DrainTokenQueue → TokenInBuffer
//   TokenOutBuffer → MonitorAndMoveDataToHost → MoveDataToHost → ResultStore → FetchResult
//
// Self-test path: StartSelfTest() spawns a producer thread that calls SubmitToken with
// TEST_INPUT_VALUE data, exercising the full new path. CompareResults is a test utility.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/data_substrate.cuh"
#include "core/host_side/device_agent.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "core/host_side/result_store.cuh"

// ============================================================
// DeviceAgent — input path
// ============================================================

bool DeviceAgent::FeedToken(uint64_t request_id, const void* h_data,
                            size_t n_elements, DType dtype, uint32_t rows,
                            uint32_t cols, uint32_t expert_hint, uint64_t feed_seq,
                            const volatile uint32_t* expert_residency,
                            bool nonblocking, bool allow_reroute)
{
    std::unique_lock<std::mutex> lock(token_queue_mutex_);
    if (nonblocking && token_queue_.size() >= N_TOKEN_BUFFER) return false;
    token_queue_cv_.wait(lock, [this, expert_residency, expert_hint] {
        return token_queue_.size() < N_TOKEN_BUFFER || feed_stop_ ||
            (expert_residency && (!*expert_residency ||
             h_drain_sig_->expert_drain[expert_hint].load(cuda::memory_order_acquire) != 0u));
    });
    if (feed_stop_ || (expert_residency && (!*expert_residency ||
            h_drain_sig_->expert_drain[expert_hint].load(cuda::memory_order_acquire) != 0u)))
        return false;
    const size_t nbytes = n_elements * DTypeBytes(dtype);
    const uint8_t* bytes = static_cast<const uint8_t*>(h_data);
    const bool tracked = expert_residency && expert_hint < MAX_EXPERT_ID &&
        h_drain_sig_->active_balance.load(cuda::memory_order_acquire) != 0u;
    if (tracked) {
        // A second live use of the same key cannot safely transfer ownership.
        if (!expert_demands_.emplace(request_id, ExpertDemand{expert_hint, rows}).second)
            return false;
        h_drain_sig_->expert_rows[expert_hint].fetch_add(rows, cuda::memory_order_release);
        h_drain_sig_->outstanding_rows.fetch_add(rows, cuda::memory_order_release);
    }
    has_accepted_input_.store(true);
    token_queue_.push({request_id, std::vector<uint8_t>(bytes, bytes + nbytes),
                       dtype, rows, cols, expert_hint, feed_seq, tracked && allow_reroute});
    if (expert_hint < MAX_EXPERT_ID) ++queued_per_expert_[expert_hint];
    token_queue_cv_.notify_one();
    return true;
}

void DeviceAgent::CompleteExpertDemand(uint64_t request_id)
{
    std::lock_guard<std::mutex> lock(token_queue_mutex_);
    auto it = expert_demands_.find(request_id);
    if (it == expert_demands_.end()) return;
    const ExpertDemand d = it->second;
    h_drain_sig_->expert_rows[d.expert].fetch_sub(d.rows, cuda::memory_order_release);
    h_drain_sig_->outstanding_rows.fetch_sub(d.rows, cuda::memory_order_release);
    expert_demands_.erase(it);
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

bool DeviceAgent::HasExecutionPlan() const
{
    // Program: acquire load of the feeder's entry cache (set_program release-stores it
    // after every device acked the install, before admission resumes).
    if (ActiveProgramEntryPc() != INVALID_PC) return true;
    // Pipeline: the device-written pinned descriptor. volatile so every call re-reads
    // host memory; ordering against the device write comes from set_pipeline's ack
    // (SendCommand's acquire load of the slot the device completed after its
    // __threadfence_system()).
    if (h_pipeline_ == nullptr) return false;
    const volatile uint32_t* n_stages = &h_pipeline_->n_stages;
    return *n_stages != 0u;
}

void DeviceAgent::BumpTerminalMirror(bool term_in, uint32_t slot, BufferStatus status)
{
    // Issue #162/#164 host→device mirror DMA — the written-to-HBM hint that
    // every device loop polls in place of the host-mapped authoritative word.
    // Staging rows are disjoint per pool (MoveIn = row 0, MoveOut = row 1), so
    // the two host threads never race on a staging slot.
    //
    // Fix 1 (#164): the copy is SYNCHRONIZED here, so when this returns the
    // mirror has visibly landed. Callers MUST invoke this BEFORE their
    // authoritative store (mirror first, authoritative last) — otherwise a
    // stale device mirror store arriving after this DMA can overwrite it.
    // Fix 2a (#164): a mirror DMA failure is FATAL. A stale mirror that
    // self-healing never repairs (nothing repolls a not-READY word) is a
    // permanent slot leak / issuer hang, so we abort loudly instead of leaking.
    // A missing mirror wire is NOT a failure: configs that never allocate the
    // mirror leave this path a legitimate no-op and fall back to authoritative.
    if (slot >= (uint32_t)N_TERMINAL) return;
    if (terminal_mirror_stream_ == nullptr || h_term_hint_stage_ == nullptr) return;
    const uint32_t buf = term_in ? 0u : 1u;
    uint32_t* stage = &h_term_hint_stage_[buf * (uint32_t)N_TERMINAL + slot];
    *stage = (uint32_t)status;
    void* dst = term_in ? (void*)(d_term_in_hint_ + slot)
                        : (void*)(d_term_out_hint_ + slot);
    cudaError_t st = cudaMemcpyAsync(dst, stage, sizeof(uint32_t),
                                     cudaMemcpyHostToDevice,
                                     terminal_mirror_stream_);
    if (st == cudaSuccess) st = cudaStreamSynchronize(terminal_mirror_stream_);
    if (st != cudaSuccess) {
        std::fprintf(stderr,
                     "[gpu%d] FATAL: mirror DMA %s slot %u -> status %d failed: %s\n",
                     gpu_, term_in ? "in" : "out", slot, (int)status,
                     cudaGetErrorString(st));
        std::abort();
    }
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
        // Retraction removes residency first. Finish already admitted/queued work;
        // never discard requests whose callers still expect a result. FeedToken
        // rejects a stale routing choice while the drain is armed (including ACK).
        // The queue lock makes the final empty check atomic with host admission.
        for (uint32_t e = 0; e < (uint32_t)MAX_EXPERT_ID; e++) {
            if (h_drain_sig_->expert_drain[e].load(cuda::memory_order_acquire) != 1u) continue;
            token_queue_cv_.notify_all();
            if (queued_per_expert_[e] != 0u) continue;
            bool admitted = false;
            for (auto* ti : h_tib_) {
                const BufferStatus status = ti->status.load(cuda::memory_order_acquire);
                if ((status == B_READY || status == B_INUSE || status == B_FILLING) && ti->expert_id == e) {
                    admitted = true;
                    break;
                }
            }
            if (!admitted) h_drain_sig_->expert_drain[e].store(2u, cuda::memory_order_release);
        }
        if (feed_stop_ && token_queue_.empty()) break;
        if (token_queue_.empty()) continue;   // woke for a drain/timeout; nothing to process
        TokenBatchRequest req = std::move(token_queue_.front());
        token_queue_.pop();
        if (req.expert_hint < MAX_EXPERT_ID) --queued_per_expert_[req.expert_hint];
        move_in_inflight_ = true;
        token_queue_cv_.notify_all();
        lock.unlock();

        // Only an unstarted, exclusively owned popped request may be handed off. The
        // target admits nonblocking; on success it owns a copy and cannot reroute again.
        if (req.reroutable && expert_reroute_ && expert_reroute_(logical_id_,
                req.request_id, req.data.data(), req.data.size() / DTypeBytes(req.dtype),
                req.dtype, req.rows, req.cols, req.expert_hint)) {
            CompleteExpertDemand(req.request_id);
            std::lock_guard<std::mutex> done_lock(token_queue_mutex_);
            move_in_inflight_ = false;
            token_queue_cv_.notify_all();
            continue;
        }

        // The replica remains SE_ACTIVE until host admission and active jobs
        // drain. A request already popped here must finish, even after revoke.
        bool discarded = false;
        while (!feed_stop_ && !discarded) {
            bool found = false;
            for (int i = 0; i < (int)N_TERMINAL; i++) {
                DataBlock* ti = h_tib_[i];
                BufferStatus expected = B_CLEANED;
                if (ti->status.compare_exchange_strong(expected, B_FILLING,   // R7: CAS claim (was load+store)
                        cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) {
                    // #164: no B_FILLING mirror write — the device has no reader
                    // for it; the only host term_in mirror that matters is the
                    // B_READY publish below (mirror first, authoritative last).
                    // Host batches are tightly packed; DataBlock rows use the
                    // compile-time physical pitch. Preserve that distinction.
                    const size_t elem_bytes = DTypeBytes(req.dtype);
                    const cudaError_t matrix_copy = cudaMemcpy2D(
                        ti->matrix, (size_t)ti->token_col_cap * elem_bytes,
                        req.data.data(), (size_t)req.cols * elem_bytes,
                        (size_t)req.cols * elem_bytes, req.rows,
                        cudaMemcpyHostToDevice);
                    if (matrix_copy != cudaSuccess) {
                        std::fprintf(stderr,
                                     "[gpu%d] active input copy failed for request %llu: %s\n",
                                     gpu_, (unsigned long long)req.request_id,
                                     cudaGetErrorString(matrix_copy));
                        // #164: mirror B_CLEANED FIRST (sync'd in BumpTerminalMirror),
                        // then release authoritative — mirror first, authoritative last.
                        BumpTerminalMirror(true, (uint32_t)i, B_CLEANED);
                        SubstrateReleaseToCleaned(ti);
                        discarded = true;
                        found = true;
                        break;
                    }
                    ti->epoch_id    = 0;
                    ti->token_row_n = req.rows;
                    ti->token_col_n = req.cols;
                    ti->expert_id   = req.expert_hint;
                    ti->request_id  = req.request_id;
                    ti->feed_seq    = req.feed_seq;   // #187 I3 admission order
                    ti->dtype       = req.dtype;
                    // Step 2: stamp the program entry pc onto the admitted terminal-input block.
                    // Reads the host-side active-entry cache (set by set_program after all-device ack).
                    // INVALID_PC (no program loaded) → block takes the non-program path (the
                    // installed PipelineDescriptor; SubmitTokenTyped refused it if there was none).
                    ti->pc          = ActiveProgramEntryPc();
                    // Issue #190 §3.3: the entry stage is layer 0's first op —
                    // make its layer_idx cache deterministic (the decode back
                    // edge stamps the same value; downstream stages get
                    // program-stamped layer_idx via the Step-2 sink stamp).
                    ti->layer_idx   = 0;
                    // R7: stamp per-row token identity at model ingest (D1.8). seq_id from the request id
                    //   (one sequence per terminal block today); pos = row index. The token_id arena is
                    //   device HBM, so stage on host + copy. n_rows_meta was set at allocation.
                    if (ti->token_id) {
                        std::vector<TokenId> stage(ti->token_row_n);
                        // Review 1.4: a request_id naming an armed slot
                        // stamps that slot's 64-bit sequence identity, so
                        // the prefill rows and the back edge's fed rows bind
                        // as ONE sequence through the identity table.
                        const uint64_t seq = ResolveSeqId(req.request_id);
                        for (uint32_t r = 0; r < ti->token_row_n; ++r) {
                            stage[r].seq_id   = seq;
                            stage[r].pos      = r;
                            // D1.8/#34: rows this sequence contributes in this window —
                            // the per-sequence re-gather gate unit.
                            stage[r].seq_rows = ti->token_row_n;
                        }
                        const cudaError_t token_copy = cudaMemcpy(
                            ti->token_id, stage.data(),
                            (size_t)ti->token_row_n * sizeof(TokenId),
                            cudaMemcpyHostToDevice);
                        if (token_copy != cudaSuccess) {
                            std::fprintf(
                                stderr,
                                "[gpu%d] token-id input copy failed for request %llu: %s\n",
                                gpu_, (unsigned long long)req.request_id,
                                cudaGetErrorString(token_copy));
                            // #164: mirror B_CLEANED first, then authoritative.
                            BumpTerminalMirror(true, (uint32_t)i, B_CLEANED);
                            SubstrateReleaseToCleaned(ti);
                            discarded = true;
                            found = true;
                            break;
                        }
                    }
                    // #164: mirror B_READY FIRST (sync'd in BumpTerminalMirror),
                    // then authoritative last — so a stale device mirror store can
                    // never overwrite this publish once B_READY is host-visible.
                    BumpTerminalMirror(true, (uint32_t)i, B_READY);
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
        for (int i = 0; i < (int)N_TERMINAL; i++) {
            DataBlock* this_to = h_tob_[i];
            if (this_to->status.load(cuda::memory_order_acquire) == B_READY) {
                this_to->status.store(B_INUSE, cuda::memory_order_release);
                // #164: no B_INUSE mirror write — the device has no reader for it;
                // the only host term_out mirror that matters is the B_CLEANED
                // release below (mirror first, authoritative last).
                // Issue #29: read the terminal TokenId sidecar FIRST so the single Put
                // publishes payload + witness atomically (no fetcher wake-up window).
                std::vector<TokenId> ids;
                bool token_sidecar_ok = true;
                if (this_to->token_id != nullptr) {
                    const uint32_t n = std::min(this_to->token_row_n, this_to->n_rows_meta);
                    if (n > 0u) {
                        ids.resize(n);
                        const cudaError_t token_copy = cudaMemcpy(
                            ids.data(), this_to->token_id,
                            (size_t)n * sizeof(TokenId), cudaMemcpyDeviceToHost);
                        if (token_copy != cudaSuccess) {
                            std::fprintf(
                                stderr,
                                "[gpu%d] token-id output copy failed for request %llu: %s\n",
                                gpu_, (unsigned long long)this_to->request_id,
                                cudaGetErrorString(token_copy));
                            token_sidecar_ok = false;
                            ids.clear();
                        }
                        const cudaError_t token_clear = cudaMemset(
                            this_to->token_id, 0, (size_t)n * sizeof(TokenId));
                        if (token_clear != cudaSuccess) {
                            std::fprintf(
                                stderr,
                                "[gpu%d] token-id output clear failed for request %llu: %s\n",
                                gpu_, (unsigned long long)this_to->request_id,
                                cudaGetErrorString(token_clear));
                            token_sidecar_ok = false;
                        }
                    }
                }
                // Host fetch stays FP32 for API compatibility; BF16 terminal storage
                // is widened explicitly in MoveDataToHost.
                if (!token_sidecar_ok) {
                    std::fprintf(stderr,
                                 "[gpu%d] suppressing request %llu after token sidecar failure\n",
                                 gpu_, (unsigned long long)this_to->request_id);
                } else if (this_to->dtype != DType::F32 && this_to->dtype != DType::BF16) {
                    printf("[gpu%d] terminal-out block holds unsupported dtype %u\n",
                           gpu_, (unsigned)this_to->dtype);
                } else {
                    const TensorShapeStatus shape = ValidateTensorShape(
                        this_to->matrix,
                        (size_t)this_to->token_row_n * this_to->token_col_n,
                        this_to->token_row_n,
                        this_to->token_col_n);
                    if (shape != TensorShapeStatus::Ok ||
                        this_to->token_col_n > this_to->token_col_cap) {
                        printf("[gpu%d] invalid terminal-out shape rows=%u cols=%u cap=%u\n",
                               gpu_, this_to->token_row_n, this_to->token_col_n,
                               this_to->token_col_cap);
                    } else {
                        const bool copied = MoveDataToHost(this_to->matrix, this_to->dtype,
                                       this_to->request_id,
                                       this_to->token_row_n, this_to->token_col_n,
                                       this_to->token_col_cap, std::move(ids));
                        if (copied) CompleteExpertDemand(this_to->request_id);
                    }
                }
                // #164: mirror B_CLEANED FIRST (sync'd in BumpTerminalMirror), then release
                // authoritative — the device's term_out sink claim (TryClaimCleanBlock)
                // polls this mirror for B_CLEANED, so a lost DMA would stall it forever.
                BumpTerminalMirror(false, (uint32_t)i, B_CLEANED);
                SubstrateReleaseToCleaned(this_to);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(HOST_MONITOR_SLEEP_MS));
    }
}

bool DeviceAgent::MoveDataToHost(void* src, DType dtype, uint64_t request_id,
                                 uint32_t rows, uint32_t cols, uint32_t row_stride,
                                 std::vector<TokenId> token_ids)
{
    const size_t n_elements = (size_t)rows * cols;
    std::vector<float> result(n_elements);
    const size_t elem_bytes = DTypeBytes(dtype);
    cudaError_t copy_status = cudaSuccess;
    if (dtype == DType::F32) {
        copy_status = cudaMemcpy2D(
            result.data(), (size_t)cols * sizeof(float),
            src, (size_t)row_stride * sizeof(float),
            (size_t)cols * sizeof(float), rows, cudaMemcpyDeviceToHost);
    } else {
        std::vector<uint16_t> bf16(n_elements);
        copy_status = cudaMemcpy2D(
            bf16.data(), (size_t)cols * sizeof(uint16_t),
            src, (size_t)row_stride * sizeof(uint16_t),
            (size_t)cols * sizeof(uint16_t), rows, cudaMemcpyDeviceToHost);
        if (copy_status == cudaSuccess) {
            for (size_t i = 0u; i < n_elements; i++) {
                const uint32_t bits = (uint32_t)bf16[i] << 16u;
                std::memcpy(&result[i], &bits, sizeof(float));
            }
        }
    }
    if (copy_status != cudaSuccess) {
        std::fprintf(stderr,
                     "[gpu%d] active output copy failed for request %llu: %s\n",
                     gpu_, (unsigned long long)request_id,
                     cudaGetErrorString(copy_status));
        return false;
    }
    const cudaError_t clear_status = cudaMemset2D(
        src, (size_t)row_stride * elem_bytes, 0,
        (size_t)cols * elem_bytes, rows);
    if (clear_status != cudaSuccess) {
        std::fprintf(stderr,
                     "[gpu%d] active output clear failed for request %llu: %s\n",
                     gpu_, (unsigned long long)request_id,
                     cudaGetErrorString(clear_status));
    }

    if (result_store_) {
        // Review 1.6-b: a back-edge-fed batch decode block arrives under the
        // batch-namespace request_id and its rows belong to DIFFERENT armed
        // slots. Demux per row through the sequence identity table and
        // re-key each row's result under its slot id — clients keep fetching
        // by the slot handle they armed, so batching is invisible to them.
        // A row whose identity has no live binding (released mid-flight) is
        // dropped with a warning: nobody is waiting for it.
        if (request_id >= tapid::kDecodeBatchReqIdBase) {
            if (rows > (uint32_t)tapid::MAX_DECODE_SLOTS ||
                token_ids.size() != (size_t)rows) {
                std::fprintf(stderr,
                             "[gpu%d] decode batch block shape mismatch "
                             "(rows=%u ids=%zu); results dropped\n",
                             gpu_, rows, token_ids.size());
            } else {
                int row_slot[(uint32_t)tapid::MAX_DECODE_SLOTS];
                uint32_t dropped = 0u;
                for (uint32_t r = 0; r < rows; r++) {
                    row_slot[r] = SlotForSeqId(token_ids[r].seq_id);
                    if (row_slot[r] < 0) dropped++;
                }
                if (dropped != 0u) {
                    std::fprintf(stderr,
                                 "[gpu%d] decode batch: %u row(s) resolved "
                                 "to no live slot; dropped\n", gpu_, dropped);
                }
                for (uint32_t s = 0; s < (uint32_t)tapid::MAX_DECODE_SLOTS; s++) {
                    std::vector<float> s_payload;
                    std::vector<TokenId> s_ids;
                    for (uint32_t r = 0; r < rows; r++) {
                        if (row_slot[r] != (int)s) continue;
                        s_payload.insert(
                            s_payload.end(),
                            result.begin() + (size_t)r * cols,
                            result.begin() + (size_t)(r + 1) * cols);
                        s_ids.push_back(token_ids[r]);
                    }
                    if (s_ids.empty()) continue;
                    // Size BEFORE the moves: argument evaluation order is
                    // unspecified — with std::move(s_ids) later in the same
                    // call, gcc's right-to-left order emptied s_ids before
                    // s_ids.size() was read (rows=0, payload intact).
                    const uint32_t s_rows = (uint32_t)s_ids.size();
                    result_store_->Put(s, std::move(s_payload),
                                       s_rows, cols,
                                       std::move(s_ids),
                                       (uint32_t)logical_id_);
                }
            }
        } else {
            // PR#201 review finding 6: the direct path stores under a
            // REUSABLE key — a decode slot id the client fetches by. A dead
            // generation's late output (its sequence canceled or released
            // between the block's device publish and this host copy) must
            // not land in the queue: the slot's next generation would drain
            // it as its own. Keep the block only when its sidecar identity
            // still binds to the key — the slot's current arming, or the
            // pass-through stamping of an unarmed slot.
            const uint64_t row_seq =
                token_ids.empty() ? 0u : token_ids[0].seq_id;
            if (ResultBindsToKey(request_id, row_seq)) {
                result_store_->Put(request_id, std::move(result), rows, cols,
                                   std::move(token_ids), (uint32_t)logical_id_);
            } else {
                std::fprintf(stderr,
                             "[gpu%d] dropped stale-generation result for "
                             "request %llu (sidecar seq %llu no longer binds; "
                             "slot now armed as %llu)\n",
                             gpu_, (unsigned long long)request_id,
                             (unsigned long long)row_seq,
                             (unsigned long long)kv_slot_seq_[request_id]);
            }
        }
    }
    return true;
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
            RouteToDevice(req.request_id, req.data.data(),
                          req.data.size() / DTypeBytes(req.dtype), req.dtype,
                          req.rows, req.cols, req.expert_hint);
            lk.lock();
            feeder_inflight_ = false;
            lk.unlock();
            feeder_cv_.notify_all();
        }
    });
}

void HostScheduler::RouteToDevice(uint64_t request_id, const void* data,
                                  size_t n_elements, DType dtype, uint32_t rows,
                                  uint32_t cols, uint32_t expert_hint)
{
    // Issue #187: TP feeds the SAME request to every rank of the group, in one
    // host-global order (feed_seq), so each rank's strict admission sees the
    // same sequence. The feeder thread is the only caller, so the counter needs
    // no lock; set_program resets it while admission is blocked.
    const tapid::ps::ParallelPlan plan = active_plan();
    // Issue #187 F3: capture this request's replica policy at feed time, keyed by
    // request_id, so a later set_program (which rewrites the global default) can
    // never change how an already-submitted, unfetched request is collected and
    // verified. The feeder thread is the only caller, so plan/request are stable
    // until FeedToken below.
    result_store_.SetRequestPolicy(
        request_id,
        tapid::ps::ResultCopiesForPlan(plan),
        (uint32_t)plan.residual_owner,
        (plan.flags & tapid::ps::PLAN_VERIFY_REPLICAS) != 0u);
    if (tapid::ps::IsTp(plan)) {
        const uint64_t seq = next_feed_seq_++;
        for (int d = 0; d < (int)active_device_count_; d++) {
            if (((plan.tp_group >> d) & 1u) == 0u) continue;
            agents_[d]->FeedToken(request_id, data, n_elements, dtype, rows, cols,
                                  expert_hint, seq);
        }
        return;
    }

    while (true) {
        int target = -1;
        size_t min_q = SIZE_MAX;
        for (int d = 0; d < (int)active_device_count_; d++) {
            if (!h_router_map_->expert_to_devices[expert_hint][d]) continue;
            size_t q = agents_[d]->TokenQueueSize();
            if (q < min_q) { min_q = q; target = d; }
        }
        if (target < 0) return;
        if (agents_[target]->FeedToken(request_id, data, n_elements, dtype,
                rows, cols, expert_hint, 0u,
                &h_router_map_->expert_to_devices[expert_hint][target], true)) return;
        if (agents_[target]->IsStopped()) return;
        std::this_thread::yield();
    }

}

// ============================================================
// HostScheduler — public I/O API
// ============================================================

bool HostScheduler::HasExecutionPlan() const
{
    if (active_device_count_ == 0u) return false;
    for (uint32_t i = 0u; i < active_device_count_; i++) {
        if (!agents_[i] || !agents_[i]->HasExecutionPlan()) return false;
    }
    return true;
}

TensorShapeStatus HostScheduler::SubmitToken(uint64_t request_id, const float* data,
                                             size_t n_elements, uint32_t rows,
                                             uint32_t cols, uint32_t expert_hint)
{
    return SubmitTokenTyped(request_id, data, n_elements, DType::F32,
                            rows, cols, expert_hint);
}

TensorShapeStatus HostScheduler::SubmitTokenTyped(
    uint64_t request_id, const void* data, size_t n_elements, DType dtype,
    uint32_t rows, uint32_t cols, uint32_t expert_hint)
{
    const TensorShapeStatus shape = ValidateTensorShape(data, n_elements, rows, cols);
    if (shape != TensorShapeStatus::Ok) return shape;
    if (dtype != DType::F32 && dtype != DType::BF16) {
        return TensorShapeStatus::ElementCountMismatch;
    }

    // Warn ONCE if work arrives before every active device has any weight source.
    // DenseWeight-only pipelines are fully bound and must not receive the older
    // ExpertPool-specific warning.
    // the only signal is the device-side "expert %u not found" printf, which
    // JobDecoder emits per job — a firehose that buries the actual cause.
    // Deliberately not a rejection: an unfed device stays runnable.
    // The relaxed load short-circuits before walking the active agent array, so
    // the steady-state cost is one atomic read.
    static std::atomic<bool> unbound_warned{false};
    bool all_weight_bound = true;
    if (!unbound_warned.load(std::memory_order_relaxed)) {
        for (uint32_t i = 0u; i < active_device_count_; i++) {
            if (!IsWeightBound((int)i)) { all_weight_bound = false; break; }
        }
    }
    if (!unbound_warned.load(std::memory_order_relaxed) && !all_weight_bound &&
        !unbound_warned.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr,
                "[Scheduler] WARNING: token submitted before every active device has "
                "DenseWeight or ExpertPool bound; weighted jobs may fail resolution.\n");
    }

    {
        std::unique_lock<std::mutex> admission_lock(admission_mutex_);
        admission_cv_.wait(admission_lock, [this] {
            return !input_admission_blocked_;
        });
    }

    // Refuse a batch nothing could ever issue. Checked AFTER the admission wait:
    // set_program / set_pipeline hold admission blocked across their install, so a
    // submit racing one waits for it and then sees its result here — and set_* then
    // submit from the same thread always passes (set_program release-publishes the
    // entry pc before unblocking; set_pipeline returns only after the device acked
    // its n_stages write). HasExecutionPlan is monotone, so no lock is needed
    // between this check and the enqueue below.
    if (!HasExecutionPlan()) {
        return TensorShapeStatus::NoExecutionPlan;
    }

    const size_t nbytes = n_elements * DTypeBytes(dtype);
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    FeedRequest req{request_id,
                    std::vector<uint8_t>(bytes, bytes + nbytes),
                    dtype, rows, cols, expert_hint};
    {
        std::lock_guard<std::mutex> lk(feeder_mutex_);
        feeder_queue_.push(std::move(req));
    }
    feeder_cv_.notify_one();
    return TensorShapeStatus::Ok;
}

TensorResult HostScheduler::FetchResult(uint64_t request_id,
                                        std::chrono::milliseconds timeout)
{
    return result_store_.Fetch(request_id, timeout);
}

bool HostScheduler::FetchResultWithTokenIds(uint64_t request_id,
                                            std::vector<float>& payload,
                                            std::vector<TokenId>& token_ids,
                                            uint32_t& rows,
                                            uint32_t& cols,
                                            std::chrono::milliseconds timeout)
{
    return result_store_.FetchWithTokenIds(request_id, timeout, payload, token_ids,
                                           rows, cols);
}

// ============================================================
// HostScheduler — self-test mode
// ============================================================

bool HostScheduler::StartSelfTest()
{
    // Op-agnostic: the caller installs what to run. Without an execution plan every
    // synthetic submit would be refused, so say so once instead of spinning.
    if (!HasExecutionPlan()) {
        fprintf(stderr, "[SelfTest] refused: no program or pipeline installed "
                        "(call set_program or set_pipeline first)\n");
        return false;
    }

    // Fixture shape, deliberately independent of ring depth, expert shape, and
    // DataBlock capacity. Those constants are allocation caps, not active dims.
    static constexpr uint32_t kSelfTestRows = 15u;
    static constexpr uint32_t kSelfTestCols = 257u;
    static_assert(kSelfTestRows <= N_ROWS_BUFFER && kSelfTestCols <= TOKEN_COL_CAP,
                  "self-test active shape must fit the DataBlock envelope");
    const size_t n_elements = (size_t)kSelfTestRows * kSelfTestCols;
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
                SubmitToken(id, feed_data.data(), n_elements,
                            kSelfTestRows, kSelfTestCols,
                            hot_expert);
            }
            batch_count++;
            if (batch_count % FEED_LONG_PAUSE_EVERY == 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_LONG_PAUSE_MS));
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(FEED_BATCH_SLEEP_MS));
        }
    });
    return true;
}
