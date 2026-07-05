#ifndef RESULT_STORE_CUH
#define RESULT_STORE_CUH

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "buffer_types.cuh"   // TokenId (issue #29 terminal sidecar witness)

// Thread-safe store for completed inference results, keyed by caller-assigned request_id.
// MoveOut thread calls Put(); caller thread calls Fetch().
// Each result is consumed once — Fetch removes the entry on success.
class ResultStore {
public:
    void Put(uint64_t request_id, std::vector<float> result,
             std::vector<TokenId> token_ids = {});

    // Blocks until request_id is ready or timeout elapses.
    // Returns empty vector on timeout.
    std::vector<float> Fetch(uint64_t request_id,
                             std::chrono::milliseconds timeout);

    // Step 4.5 (issue #29): two-witness identity oracle — fetch payload AND the
    // terminal TokenId sidecar in one shot. One-shot semantics unchanged.
    bool FetchWithTokenIds(uint64_t request_id,
                           std::chrono::milliseconds timeout,
                           std::vector<float>& payload,
                           std::vector<TokenId>& token_ids);

private:
    struct Entry {
        std::vector<float>   payload;
        std::vector<TokenId> token_ids;   // may be empty on legacy paths
    };
    std::mutex              mu_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, Entry> store_;
};

#endif // RESULT_STORE_CUH
