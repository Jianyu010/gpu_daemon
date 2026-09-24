#ifndef RESULT_STORE_CUH
#define RESULT_STORE_CUH

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/shared/buffer_types.cuh"   // TokenId (issue #29 terminal sidecar witness)

// A completed runtime-active tensor. The payload is tightly packed in row-major
// order; rows and cols are part of the value, so no result API can silently
// reconstruct active extents from compile-time allocation caps.
struct TensorResult {
    bool               ok = false;
    std::vector<float> payload;
    uint32_t           rows = 0u;
    uint32_t           cols = 0u;

    bool empty() const { return payload.empty(); }
    size_t size() const { return payload.size(); }
    float* data() { return payload.data(); }
    const float* data() const { return payload.data(); }
    float& operator[](size_t i) { return payload[i]; }
    const float& operator[](size_t i) const { return payload[i]; }
    std::vector<float>::iterator begin() { return payload.begin(); }
    std::vector<float>::iterator end() { return payload.end(); }
    std::vector<float>::const_iterator begin() const { return payload.begin(); }
    std::vector<float>::const_iterator end() const { return payload.end(); }
};

// Thread-safe store for completed inference results, keyed by caller-assigned request_id.
// MoveOut thread calls Put(); caller thread calls Fetch().
// Each result is consumed once — Fetch removes the entry on success.
class ResultStore {
public:
    // from_device: logical device that produced the result. Under TP every rank
    // of the group publishes the same request (issue #187); see SetReplicaPolicy.
    void Put(uint64_t request_id, std::vector<float> result,
             uint32_t rows, uint32_t cols,
             std::vector<TokenId> token_ids = {},
             uint32_t from_device = 0u);

    // Issue #187: how many copies of each request to expect (1 outside TP), which
    // device's copy to return, and whether to bitwise-compare the replicas first
    // (a mismatch fails the fetch loudly). Set by set_program on a full install.
    void SetReplicaPolicy(uint32_t copies, uint32_t owner_device, bool verify);

    // Blocks until request_id is ready or timeout elapses.
    // On timeout returns {ok=false, empty payload, 0, 0}.
    TensorResult Fetch(uint64_t request_id,
                       std::chrono::milliseconds timeout);

    // Step 4.5 (issue #29): two-witness identity oracle — fetch payload AND the
    // terminal TokenId sidecar in one shot. One-shot semantics unchanged.
    bool FetchWithTokenIds(uint64_t request_id,
                           std::chrono::milliseconds timeout,
                           std::vector<float>& payload,
                           std::vector<TokenId>& token_ids,
                           uint32_t& rows,
                           uint32_t& cols);

private:
    struct Entry {
        std::vector<float>   payload;
        std::vector<TokenId> token_ids;   // empty when no identity witness was requested
        uint32_t             rows;
        uint32_t             cols;
        uint32_t             device;
    };
    // Pick the returned replica once `copies_` have arrived; false on a
    // VERIFY mismatch. Caller holds mu_.
    bool TakeLocked(uint64_t request_id, Entry& out);
    std::mutex              mu_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, std::vector<Entry>> store_;
    uint32_t                copies_{1u};
    uint32_t                owner_{0u};
    bool                    verify_{false};
};

#endif // RESULT_STORE_CUH
