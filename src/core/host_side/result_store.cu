// result_store.cu — thread-safe store for completed inference results.
//
// Issue #187 F3 moved the ResultStore out of io_interface.cu so a pure-host
// unit test (tests/ut/core/result_store_test.cu) can link it without pulling in
// the whole HostScheduler/DeviceAgent runtime. The store is host-side only: no
// CUDA calls, so it needs no device and no reservation.

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "core/host_side/result_store.cuh"

void ResultStore::Put(uint64_t request_id, std::vector<float> result,
                      uint32_t rows, uint32_t cols,
                      std::vector<TokenId> token_ids, uint32_t from_device)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        store_[request_id].push_back(Entry{
            std::move(result), std::move(token_ids), rows, cols, from_device});
    }
    cv_.notify_all();
}

void ResultStore::SetReplicaPolicy(uint32_t copies, uint32_t owner_device, bool verify)
{
    std::lock_guard<std::mutex> lk(mu_);
    copies_ = copies == 0u ? 1u : copies;
    owner_ = owner_device;
    verify_ = verify;
}

void ResultStore::SetRequestPolicy(uint64_t request_id, uint32_t copies,
                                   uint32_t owner_device, bool verify)
{
    std::lock_guard<std::mutex> lk(mu_);
    request_policy_[request_id] =
        Policy{copies == 0u ? 1u : copies, owner_device, verify};
}

ResultStore::Policy ResultStore::PolicyFor(uint64_t request_id) const
{
    auto it = request_policy_.find(request_id);
    if (it != request_policy_.end()) return it->second;
    return Policy{copies_, owner_, verify_};
}

bool ResultStore::TakeLocked(uint64_t request_id, const Policy& policy, Entry& out)
{
    std::vector<Entry> entries = std::move(store_.at(request_id));
    store_.erase(request_id);
    request_policy_.erase(request_id);   // one-shot: the request and its policy go together
    size_t pick = 0u;
    for (size_t i = 0u; i < entries.size(); i++) {
        if (entries[i].device == policy.owner) { pick = i; break; }
    }
    if (policy.verify && entries.size() > 1u) {
        const Entry& ref = entries[pick];
        for (size_t i = 0u; i < entries.size(); i++) {
            const Entry& e = entries[i];
            const bool same = e.rows == ref.rows && e.cols == ref.cols &&
                              e.payload.size() == ref.payload.size() &&
                              std::memcmp(e.payload.data(), ref.payload.data(),
                                          e.payload.size() * sizeof(float)) == 0;
            if (!same) {
                size_t first = 0u;
                const size_t common = std::min(e.payload.size(), ref.payload.size());
                while (first < common &&
                       std::memcmp(&e.payload[first], &ref.payload[first], sizeof(float)) == 0)
                    ++first;
                std::fprintf(stderr,
                             "[Host] VERIFY_REPLICAS: request %llu replica from device %u "
                             "differs from device %u (shape %ux%u vs %ux%u, "
                             "first different element %zu: %.9g vs %.9g)\n",
                             (unsigned long long)request_id, e.device, ref.device,
                             e.rows, e.cols, ref.rows, ref.cols, first,
                             first < e.payload.size() ? e.payload[first] : 0.0f,
                             first < ref.payload.size() ? ref.payload[first] : 0.0f);
                return false;
            }
        }
    }
    out = std::move(entries[pick]);
    return true;
}

TensorResult ResultStore::Fetch(uint64_t request_id,
                                std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lk(mu_);
    const Policy policy = PolicyFor(request_id);
    bool ok = cv_.wait_for(lk, timeout, [&] {
        auto it = store_.find(request_id);
        return it != store_.end() && it->second.size() >= policy.copies;
    });
    if (!ok) return {};
    Entry e;
    if (!TakeLocked(request_id, policy, e)) return {};
    return TensorResult{true, std::move(e.payload), e.rows, e.cols};
}

bool ResultStore::FetchWithTokenIds(uint64_t request_id,
                                    std::chrono::milliseconds timeout,
                                    std::vector<float>& payload,
                                    std::vector<TokenId>& token_ids,
                                    uint32_t& rows,
                                    uint32_t& cols)
{
    std::unique_lock<std::mutex> lk(mu_);
    const Policy policy = PolicyFor(request_id);
    bool ok = cv_.wait_for(lk, timeout, [&] {
        auto it = store_.find(request_id);
        return it != store_.end() && it->second.size() >= policy.copies;
    });
    if (!ok) return false;
    Entry e;
    if (!TakeLocked(request_id, policy, e)) return false;
    payload   = std::move(e.payload);
    token_ids = std::move(e.token_ids);
    rows      = e.rows;
    cols      = e.cols;
    return true;
}