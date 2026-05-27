#ifndef RESULT_STORE_CUH
#define RESULT_STORE_CUH

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

// Thread-safe store for completed inference results, keyed by caller-assigned request_id.
// MoveOut thread calls Put(); caller thread calls Fetch().
// Each result is consumed once — Fetch removes the entry on success.
class ResultStore {
public:
    void Put(uint64_t request_id, std::vector<float> result);

    // Blocks until request_id is ready or timeout elapses.
    // Returns empty vector on timeout.
    std::vector<float> Fetch(uint64_t request_id,
                             std::chrono::milliseconds timeout);

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::unordered_map<uint64_t, std::vector<float>> store_;
};

#endif // RESULT_STORE_CUH
