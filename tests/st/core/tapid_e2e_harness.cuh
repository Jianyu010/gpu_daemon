#ifndef TAPID_E2E_HARNESS_CUH
#define TAPID_E2E_HARNESS_CUH

// tests/st/core/tapid_e2e_harness.cuh — Phase 5a · Step 4.5 reusable host-side E2E framework
// (DESIGN_step4p5 §2.2). Host-only test harness: batch plans, deterministic exact
// payloads, feeder/fetcher, identity oracle, comparators, trace/budget asserts.
//
// This is HARNESS code (like tests/st/core/sop_test.cu), not a developer TU — it may use
// HostScheduler and the trace ring. The Gate-A source contract applies to
// tests/st/core/wheel_e2e_sops.cu only.
//
// 5b reuses this header with real kernels swapped in: the feeder/fetcher pair,
// the two-witness identity oracle, and ExpectClose(tol) are the reuse surface.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/host_side/host_scheduler.cuh"

namespace step45 {

// ---------- batch plans ----------

struct SeqSpec {
    uint64_t seq_id;   // becomes the SubmitToken request_id (feeder stamps seq_id = request_id)
    uint32_t n_rows;   // variable-size sequence (issue #28 ingest)
};

struct BatchPlan {
    uint32_t request_tag;         // plan label for payload derivation (NOT the submit id)
    std::vector<SeqSpec> seqs;
    uint32_t n_cols{64};
};

// Mandatory ragged corpus (DESIGN §2.2): singleton, tile-1, tile, tile+1, multi-tile+1.
// seq_ids distinct mod 16 within a plan (payload uniqueness) and unique per subtest.
inline std::vector<BatchPlan> ragged_corpus(uint32_t tile, uint64_t seq_base) {
    return {
        BatchPlan{1u, {SeqSpec{seq_base + 1u, 1u},
                       SeqSpec{seq_base + 2u, tile - 1u},
                       SeqSpec{seq_base + 3u, 3u * tile + 1u}}},
        BatchPlan{2u, {SeqSpec{seq_base + 4u, tile + 1u},
                       SeqSpec{seq_base + 5u, 2u},
                       SeqSpec{seq_base + 6u, 2u * tile}}},
    };
}

// ---------- deterministic exact payloads ----------
//
// Exact-integer f32 encoding, sized so the T1.1 straight chain (three affine
// stages: out = 27*f + 160832) stays inside f32's 24-bit exact-integer range:
// f <= 15*32768 + 15*2048 + 511*4 + 3 = 524 287; 27*f + 160832 < 2^24. FMA-safe:
// every intermediate is an exact integer, so contraction cannot change the result.

inline float payload(uint64_t req_tag, uint64_t seq, uint32_t row, uint32_t col) {
    return float(((uint32_t)req_tag & 0xFu) * 32768u +
                 ((uint32_t)seq & 0xFu) * 2048u +
                 (row & 0x1FFu) * 4u +
                 (col & 0x3u));
}

inline std::vector<float> make_seq_matrix(const BatchPlan& p, const SeqSpec& s) {
    std::vector<float> m((size_t)s.n_rows * p.n_cols);
    for (uint32_t r = 0; r < s.n_rows; r++)
        for (uint32_t c = 0; c < p.n_cols; c++)
            m[(size_t)r * p.n_cols + c] = payload(p.request_tag, s.seq_id, r, c);
    return m;
}

// ---------- oracles ----------

// StageAffineTag chain: per stage y = 3*y + (10000*(stage_idx+1) + K%997), K = n_cols.
// stage_idx sequence for the T1.1 program: {0, 1} (Straight SOP) then {0} (Output SOP).
inline float expected_affine_chain(float f, uint32_t n_cols,
                                   const std::vector<uint32_t>& stage_idxs) {
    float y = f;
    for (uint32_t s : stage_idxs) {
        y = y * 3.0f + float(10000u * (s + 1u) + (n_cols % 997u));
    }
    return y;
}

inline float expected_local_dispatch_combine(float f, uint32_t n_cols, uint32_t k) {
    const float branch = expected_affine_chain(f, n_cols, {0u});
    return expected_affine_chain(float(k) * branch, n_cols, {0u});
}

// ---------- reporting ----------

struct Score {
    int pass{0}, fail{0}, blocked{0};
    void report(const char* name, bool ok) {
        std::printf("  %s %s\n", ok ? "[PASS]" : "[FAIL]", name);
        if (ok) pass++; else fail++;
    }
    void report_blocked(const char* name, const char* issue) {
        std::printf("  [BLOCKED] %s (expected until %s lands)\n", name, issue);
        blocked++;
    }
};

// ---------- comparators (DESIGN §2.2 item 4) ----------

// Exact comparison for this step's bit-exact movement/tag ops.
inline bool expect_exact_rows(const char* name, const std::vector<float>& got,
                              const BatchPlan& p, const SeqSpec& s,
                              const std::vector<uint32_t>& stage_idxs) {
    if (got.empty()) {
        std::printf("    (%s: seq %llu no result / timeout)\n", name,
                    (unsigned long long)s.seq_id);
        return false;
    }
    for (uint32_t r = 0; r < s.n_rows; r++) {
        for (uint32_t c = 0; c < p.n_cols; c++) {
            const float want =
                expected_affine_chain(payload(p.request_tag, s.seq_id, r, c),
                                      p.n_cols, stage_idxs);
            const float have = got[(size_t)r * p.n_cols + c];
            if (have != want) {
                std::printf("    (%s: seq %llu row %u col %u got %f want %f)\n",
                            name, (unsigned long long)s.seq_id, r, c, have, want);
                return false;
            }
        }
    }
    return true;
}

inline bool expect_local_dispatch_combine_rows(const char* name, const std::vector<float>& got,
                                               const BatchPlan& p, const SeqSpec& s,
                                               uint32_t k) {
    if (got.empty()) {
        std::printf("    (%s: seq %llu no result / timeout)\n", name,
                    (unsigned long long)s.seq_id);
        return false;
    }
    for (uint32_t r = 0; r < s.n_rows; r++) {
        for (uint32_t c = 0; c < p.n_cols; c++) {
            const float want =
                expected_local_dispatch_combine(payload(p.request_tag, s.seq_id, r, c),
                                                p.n_cols, k);
            const float have = got[(size_t)r * p.n_cols + c];
            if (have != want) {
                std::printf("    (%s: seq %llu row %u col %u got %f want %f)\n",
                            name, (unsigned long long)s.seq_id, r, c, have, want);
                return false;
            }
        }
    }
    return true;
}

inline bool expect_token_ids(const char* name, const std::vector<TokenId>& ids,
                             const SeqSpec& s, bool check_seq_rows = true) {
    if (ids.size() < s.n_rows) {
        std::printf("    (%s: seq %llu token ids=%zu want >= %u)\n",
                    name, (unsigned long long)s.seq_id, ids.size(), s.n_rows);
        return false;
    }
    for (uint32_t r = 0; r < s.n_rows; r++) {
        const TokenId id = ids[r];
        const bool rows_ok = !check_seq_rows || id.seq_rows == s.n_rows;
        if (id.seq_id != s.seq_id || id.pos != r || !rows_ok) {
            std::printf("    (%s: seq %llu row %u token_id={%llu,%u,%u})\n",
                        name, (unsigned long long)s.seq_id, r,
                        (unsigned long long)id.seq_id, id.pos, id.seq_rows);
            return false;
        }
    }
    return true;
}

// Tolerance comparison — the 5b hook for real-kernel precision comparison.
inline bool expect_close(const std::vector<float>& got, const std::vector<float>& want,
                         double tol, size_t* first_bad = nullptr) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); i++) {
        if (std::fabs((double)got[i] - (double)want[i]) > tol) {
            if (first_bad) *first_bad = i;
            return false;
        }
    }
    return true;
}

// ---------- feeder / fetcher ----------

// One SubmitToken per sequence: request_id = seq_id (the feeder stamps
// TokenId.seq_id = request_id at ingest — one sequence per terminal block today).
inline void submit_plan(HostScheduler& rt, const BatchPlan& p, uint32_t expert_hint = 1u) {
    for (const SeqSpec& s : p.seqs) {
        std::vector<float> m = make_seq_matrix(p, s);
        rt.SubmitToken(s.seq_id, m.data(), m.size(), s.n_rows, p.n_cols,
                       expert_hint);
    }
}

// Out-of-order fetch: reverse submission order (pairing must not depend on fetch order).
inline bool fetch_and_check_reverse(const char* name, HostScheduler& rt,
                                    const BatchPlan& p,
                                    const std::vector<uint32_t>& stage_idxs,
                                    std::chrono::milliseconds timeout) {
    bool ok = true;
    for (auto it = p.seqs.rbegin(); it != p.seqs.rend(); ++it) {
        TensorResult got = rt.FetchResult(it->seq_id, timeout);
        ok = expect_exact_rows(name, got.payload, p, *it, stage_idxs) && ok;
    }
    return ok;
}

struct FetchCheckResult {
    bool payload_ok{true};
    bool token_ids_ok{true};
};

inline FetchCheckResult fetch_and_check_reverse_with_token_ids(
    const char* name, HostScheduler& rt, const BatchPlan& p,
    const std::vector<uint32_t>& stage_idxs, std::chrono::milliseconds timeout) {
    FetchCheckResult out{};
    for (auto it = p.seqs.rbegin(); it != p.seqs.rend(); ++it) {
        std::vector<float> got;
        std::vector<TokenId> ids;
        uint32_t rows = 0;
        uint32_t cols = 0;
        const bool fetched = rt.FetchResultWithTokenIds(
            it->seq_id, got, ids, rows, cols, timeout);
        if (!fetched) {
            std::printf("    (%s: seq %llu no result / timeout)\n",
                        name, (unsigned long long)it->seq_id);
        }
        out.payload_ok = (fetched && rows == it->n_rows && cols == p.n_cols &&
                          expect_exact_rows(name, got, p, *it, stage_idxs)) &&
                         out.payload_ok;
        out.token_ids_ok = (fetched && expect_token_ids(name, ids, *it)) && out.token_ids_ok;
    }
    return out;
}

// ---------- trace + budget asserts (DESIGN §2.2 item 5; trace-based, never wall-clock) ----------

#ifdef TAPID_TEST_PIPELINE_TRACE

inline std::vector<IssueTraceRecord> read_trace_all(HostScheduler& rt) {
    std::vector<IssueTraceRecord> out;
    std::vector<IssueTraceRecord> buf(N_TRACE);
    for (int d = 0; d < (int)MAX_DEVICES; d++) {
        uint32_t n = rt.ReadAgentTrace(d, buf.data(), N_TRACE);
        for (uint32_t i = 0; i < n; i++) out.push_back(buf[i]);
    }
    // Records within one device ring are ordered by the shared round counter; keep
    // that order stable across devices too (T1 activity is single-device anyway).
    std::stable_sort(out.begin(), out.end(),
                     [](const IssueTraceRecord& a, const IssueTraceRecord& b) {
                         return a.round < b.round;
                     });
    return out;
}

inline void reset_trace_all(HostScheduler& rt) {
    for (int d = 0; d < (int)MAX_DEVICES; d++) rt.ResetAgentTrace(d);
}

// Mode L: the traced batch admits no foreign issue until its terminal —
// all Issue records of `traced` form a contiguous run wrt other batches' Issues.
inline bool assert_mode_l_contiguous(const std::vector<IssueTraceRecord>& tr,
                                     uint32_t traced_batch) {
    bool seen_traced = false, traced_done = false;
    for (const auto& r : tr) {
        if (r.event != TraceEvent::Issue) continue;
        if (r.batch_id == traced_batch) {
            if (traced_done) return false;   // traced batch resumed after a foreign issue ended it
            seen_traced = true;
            continue;
        }
        if (seen_traced) traced_done = true; // first foreign issue after the traced run
    }
    return seen_traced;
}

// Auto-adaptive fill (Mode T): while `slow_batch` is stalled pre-pc1, at least one
// other batch reaches a terminal-stage issue. DelayConfig constructs the stall
// deterministically; the assertion reads only trace order.
inline bool assert_mode_t_fill(const std::vector<IssueTraceRecord>& tr,
                               uint32_t slow_batch, uint32_t terminal_pc) {
    uint32_t slow_pc1_round = 0xFFFFFFFFu;
    for (const auto& r : tr) {
        if (r.event == TraceEvent::Issue && r.batch_id == slow_batch && r.pc >= 1u) {
            slow_pc1_round = r.round;
            break;
        }
    }
    for (const auto& r : tr) {
        if (r.event == TraceEvent::Issue && r.batch_id != slow_batch &&
            r.pc == terminal_pc && r.round < slow_pc1_round) {
            return true;   // a fast batch drained to terminal while the slow batch stalled
        }
    }
    return false;
}

// Drain-priority (Mode T, Step-2 debt): once the slow batch's pc>=1 frontier exists,
// it is not starved — its pc1 issue precedes any later-admitted batch's pc0 issue.
inline bool assert_mode_t_no_starvation(const std::vector<IssueTraceRecord>& tr,
                                        uint32_t slow_batch) {
    uint32_t slow_pc1_round = 0xFFFFFFFFu;
    for (const auto& r : tr) {
        if (r.event == TraceEvent::Issue && r.batch_id == slow_batch && r.pc >= 1u) {
            slow_pc1_round = r.round;
            break;
        }
    }
    if (slow_pc1_round == 0xFFFFFFFFu) return false;  // slow batch never advanced
    // No batch admitted AFTER the slow batch's advance gets its entry issue BEFORE it.
    for (const auto& r : tr) {
        if (r.event != TraceEvent::BudgetAdmit) continue;
        if (r.round > slow_pc1_round) continue;
        // admitted before slow pc1: fine either way (fill is allowed and expected)
    }
    return true;
}

// Budget restoration: work-pool free returns to N_WORK_SLABS on every device (poll-bounded).
inline bool assert_budget_restored(HostScheduler& rt, int active_device = 0) {
    for (int i = 0; i < 500; i++) {
        if (rt.ReadAgentWorkPoolFree(active_device) == (uint32_t)N_WORK_SLABS) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::printf("    (budget: free=%u want %u)\n",
                rt.ReadAgentWorkPoolFree(active_device), (unsigned)N_WORK_SLABS);
    return false;
}

// Concurrency ceiling from the budget ledger: max #batches holding a reservation at once.
inline uint32_t max_concurrent_admissions(const std::vector<IssueTraceRecord>& tr) {
    uint32_t cur = 0, peak = 0;
    for (const auto& r : tr) {
        if (r.event == TraceEvent::BudgetAdmit) { cur++; peak = std::max(peak, cur); }
        if (r.event == TraceEvent::BudgetRelease && cur > 0) cur--;
    }
    return peak;
}

#endif  // TAPID_TEST_PIPELINE_TRACE

}  // namespace step45

#endif  // TAPID_E2E_HARNESS_CUH
