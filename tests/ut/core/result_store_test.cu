// result_store_test.cu — host-only ResultStore unit test (no GPU, no kernel).
//
// Issue #187 F3: the replica policy must be captured per request, not read from
// a global that set_program rewrites. Two cases:
//   * a request submitted under a single-card plan keeps its 1-copy policy even
//     after SetReplicaPolicy(2, ...) — Fetch() must not wait for a second copy;
//   * a request submitted under TP2+VERIFY keeps replica verification even after
//     SetReplicaPolicy(1, ...) — a mismatching second replica must still fail the
//     fetch, never be silently skipped.

#include <chrono>
#include <cstdio>
#include <vector>

#include "core/host_side/result_store.cuh"

int main()
{
    int pass = 0, fail = 0;
    auto report = [&](const char* name, bool ok) {
        printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
        if (ok) ++pass; else ++fail;
    };

    // Case 1: single-card request, then the global policy becomes TP2 (2 copies).
    // The unfetched request must still resolve from its one published copy.
    {
        ResultStore store;
        store.SetRequestPolicy(0xF30001u, 1u, 0u, false);   // captured under single card
        store.SetReplicaPolicy(2u, 0u, false);              // later TP2 install
        store.Put(0xF30001u, std::vector<float>{3.0f, 4.0f}, 1u, 2u,
                  std::vector<TokenId>{}, 0u);
        TensorResult r = store.Fetch(0xF30001u, std::chrono::milliseconds(250));
        report("F3 single->TP2: unfetched request keeps its 1-copy policy "
               "(fetch succeeds instead of waiting for a second copy)",
               r.ok && r.rows == 1u && r.cols == 2u &&
                   r.payload.size() == 2u && r.payload[0] == 3.0f);
    }

    // Case 2: TP2+VERIFY request, then the global policy becomes single card.
    // Verification must still run: a mismatching replica fails the fetch.
    {
        ResultStore store;
        store.SetRequestPolicy(0xF30002u, 2u, 1u, true);    // TP2 + VERIFY, owner=1
        store.SetReplicaPolicy(1u, 0u, false);              // later single-card install
        store.Put(0xF30002u, std::vector<float>{1.0f, 2.0f}, 1u, 2u,
                  std::vector<TokenId>{}, 1u);              // owner replica
        store.Put(0xF30002u, std::vector<float>{1.0f, 9.0f}, 1u, 2u,
                  std::vector<TokenId>{}, 0u);              // mismatching replica
        TensorResult r = store.Fetch(0xF30002u, std::chrono::milliseconds(250));
        report("F3 TP2->single: unfetched request keeps verify "
               "(mismatching replica is rejected, not skipped)",
               !r.ok && r.empty());
    }

    // Case 3: TP2+VERIFY request whose replicas DO agree resolves the owner copy.
    {
        ResultStore store;
        store.SetRequestPolicy(0xF30003u, 2u, 1u, true);
        store.Put(0xF30003u, std::vector<float>{5.0f, 6.0f}, 1u, 2u,
                  std::vector<TokenId>{}, 0u);
        store.Put(0xF30003u, std::vector<float>{5.0f, 6.0f}, 1u, 2u,
                  std::vector<TokenId>{}, 1u);              // owner
        TensorResult r = store.Fetch(0xF30003u, std::chrono::milliseconds(250));
        report("F3 TP2 verify: matching replicas resolve the owner copy",
               r.ok && r.payload.size() == 2u && r.payload[1] == 6.0f);
    }

    // Case 4 (PR#201 review finding 6): a canceled generation's queued,
    // never-fetched results are retired when its slot key is re-armed — the
    // next sequence draining the same key must not inherit the dead
    // generation's tokens.
    {
        ResultStore store;
        TokenId dead{};
        dead.seq_id = 1u;
        dead.pos    = 0u;
        store.Put(0u, std::vector<float>{1.0f, 2.0f}, 1u, 2u,
                  std::vector<TokenId>{dead}, 0u);              // dead gen, unfetched
        store.RetireGeneration(0u, 2u);                         // slot re-armed as seq 2
        std::vector<float> payload;
        std::vector<TokenId> ids;
        uint32_t rows = 0u, cols = 0u;
        const bool got = store.FetchWithTokenIds(
            0u, std::chrono::milliseconds(50), payload, ids, rows, cols);
        report("finding6: re-arming a slot retires the dead generation's "
               "queued results (next drain gets nothing)",
               !got && payload.empty());
    }

    // Case 5 (PR#201 review finding 6): the live generation's entries
    // survive the retire, and sidecar-less entries (no identity to retire
    // on) are kept.
    {
        ResultStore store;
        TokenId live{};
        live.seq_id = 7u;
        live.pos    = 0u;
        store.Put(3u, std::vector<float>{9.0f}, 1u, 1u,
                  std::vector<TokenId>{live}, 0u);              // live gen
        store.Put(3u, std::vector<float>{8.0f}, 1u, 1u,
                  std::vector<TokenId>{}, 0u);                  // unstamped
        store.RetireGeneration(3u, 7u);
        std::vector<float> payload;
        std::vector<TokenId> ids;
        uint32_t rows = 0u, cols = 0u;
        const bool got = store.FetchWithTokenIds(
            3u, std::chrono::milliseconds(50), payload, ids, rows, cols);
        report("finding6: live generation and unstamped entries survive "
               "the retire",
               got && payload.size() == 2u && payload[0] == 9.0f &&
                   payload[1] == 8.0f && ids.size() == 1u &&
                   ids[0].seq_id == 7u);
    }

    printf("result_store_test: %d passed, %d failed\n", pass, fail);
    return fail == 0 ? 0 : 1;
}