#ifndef RESULT_STORE_CUH
#define RESULT_STORE_CUH

#include <chrono>
#include <condition_variable>
#include <deque>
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

// Thread-safe store for completed inference results, keyed by caller-assigned
// request_id. MoveOut thread calls Put(); caller thread calls Fetch().
//
// Queue semantics (issue #190 decode design §3.4): a decode sequence keeps ONE
// request_id alive for its whole generation and every decode step appends a
// [1, cols] result, so entries queue per request_id instead of overwriting.
//   Put               — appends to the request's queue.
//   Fetch             — pops the OLDEST entry (one-shot flows behave exactly as
//                       before; a lone queued entry is indistinguishable).
//   FetchWithTokenIds — DRAINS the whole queue, concatenating payloads in
//                       arrival order (rows = sum of per-entry rows). This is
//                       the decode drain door: one call picks up every token
//                       produced since the last drain.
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
    // (a mismatch fails the fetch loudly). Set by set_program on a full install
    // as the DEFAULT for requests submitted under that program.
    void SetReplicaPolicy(uint32_t copies, uint32_t owner_device, bool verify);

    // Issue #187 F3: capture the replica policy that applies to ONE request at
    // submit/feed time, keyed by request_id. Fetch() resolves the request's own
    // policy (falling back to the last SetReplicaPolicy default), so a later
    // set_program that rewrites the global default no longer changes how an
    // already-submitted, unfetched request is collected and verified.
    void SetRequestPolicy(uint64_t request_id, uint32_t copies,
                          uint32_t owner_device, bool verify);

    // Blocks until at least one entry for request_id is queued or timeout
    // elapses; pops the oldest. On timeout returns {ok=false, empty payload, 0, 0}.
    TensorResult Fetch(uint64_t request_id,
                       std::chrono::milliseconds timeout);

    // Step 4.5 (issue #29): two-witness identity oracle — fetch payload AND the
    // terminal TokenId sidecar. Drains ALL queued entries for request_id
    // (issue #190 decode drain); on timeout returns false and leaves the
    // out-params untouched.
    bool FetchWithTokenIds(uint64_t request_id,
                           std::chrono::milliseconds timeout,
                           std::vector<float>& payload,
                           std::vector<TokenId>& token_ids,
                           uint32_t& rows,
                           uint32_t& cols);

    // PR#201 review finding 6: retire queued results of a DEAD generation
    // before its slot key is reused. Decode entries queue under a slot key
    // that every new generation of the slot fetches by; a canceled
    // sequence's uncollected entries would otherwise be handed to the NEXT
    // sequence that drains the same key. An entry is retired when its token
    // sidecar names a sequence other than `current_seq` — the identity the
    // slot is being re-armed with. Sidecar-less entries (golden shapes that
    // never armed the identity table) carry no generation to retire on and
    // are kept.
    void RetireGeneration(uint64_t key, uint64_t current_seq);

private:
    // Issue #187 F3: the replica-collection policy for one request (copies to
    // wait for, whose copy to return, whether to bitwise-compare replicas).
    struct Policy {
        uint32_t copies{1u};
        uint32_t owner{0u};
        bool     verify{false};
    };
    struct Entry {
        std::vector<float>   payload;
        std::vector<TokenId> token_ids;   // empty when no identity witness was requested
        uint32_t             rows;
        uint32_t             cols;
        uint32_t             device;
    };
    // Pick the returned replica once the expected count has arrived; false on a
    // VERIFY mismatch. Caller holds mu_.
    bool TakeLocked(uint64_t request_id, const Policy& policy, Entry& out);
    // The policy that governs `request_id`: its captured per-request policy, or
    // the global default when none was captured. Caller holds mu_.
    Policy PolicyFor(uint64_t request_id) const;
    std::mutex              mu_;
    std::condition_variable cv_;
    // Queue semantics (issue #190): entries FIFO per request_id; the TP replica
    // policy (issue #187) decides WHEN a batch is collectable, the queue decides
    // WHAT pops (oldest) or drains (FetchWithTokenIds).
    std::unordered_map<uint64_t, std::deque<Entry>> store_;
    std::unordered_map<uint64_t, Policy>             request_policy_;
    uint32_t                copies_{1u};
    uint32_t                owner_{0u};
    bool                    verify_{false};
};

#endif // RESULT_STORE_CUH
