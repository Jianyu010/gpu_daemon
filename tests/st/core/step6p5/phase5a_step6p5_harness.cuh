#ifndef STEP6P5_HARNESS_CUH
#define STEP6P5_HARNESS_CUH

// tests/st/core/step6p5/phase5a_step6p5_harness.cuh — Phase 5a · Step 6.5 host-side harness
// (DESIGN_step6p5 §2.2-2.3 / IMPLEMENT_step6p5 §3 C + §4 T0-T6).
//
// This is HARNESS code (like tests/st/core/tapid_e2e_harness.cuh), NOT a developer TU:
// it may include host_scheduler.cuh and use the trace ring + the scheduler-owner
// test hooks (InjectTestCoord / ReadAgentCRQ / ReadAgentRtCfg /
// TriggerHostSignalProbe). The model-operator portion of the test stays on the
// TapidRuntime facade (load_model / feed / gather / enable_coord / disable_coord
// / update_coord_params / update_config / dump_config); the scheduler-owner
// portion (Initialize / LaunchAll / InjectTestCoord / trace reads) is labeled
// harness-only and never crosses into the developer SDK boundary.
//
// Reuses the Step-4.5 batch-plan / payload / TokenId-comparator surface so the
// ragged corpus + exact-integer oracle stay common with the existing gates.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "tapid/runtime_api.cuh"
#include "tests/st/core/tapid_e2e_harness.cuh"   // step45::BatchPlan / payload / ragged_corpus / expect_token_ids

#include "phase5a_step6p5_kernels/step6p5_vocabulary.cuh"

namespace step6p5 {

// ---------- oracle (local flavor: 1 contributing device, mask = 1<<0) ----------
//
// Pipeline per layer: affine(3x+1) -> multi(stage0: 3x+1, stage1: 3x+2) ->
// route(no transform) -> dev_weighted(dev0: +1000) -> combine(1 contributor: id)
// -> terminal(+1).  Composed:
//   a = 3*in + 1
//   b = 3*a + 1 = 9*in + 4
//   c = 3*b + 2 = 27*in + 14
//   d = c + 1000 = 27*in + 1014   (dev0 tag = 1000*(0+1))
//   e = d          (1 contributor)
//   f = e + 1 = 27*in + 1015
// Exact-integer: max payload 524287 -> 27*524287+1015 = 14156764 < 2^24 (f32 exact).
inline float expected_local(float in) { return 27.0f * in + 1015.0f; }

// ---------- model-operator feed / gather ----------

struct SubmittedSeq {
    step45::SeqSpec spec;
    tapid::RequestHandle handle;
    std::vector<float> matrix;   // keep alive until gather (feed copies, but be safe)
};

// Feed every sequence in a plan through the runtime facade. The request_id is
// auto-incremented by TapidRuntime; the handle is the correlation key.
inline std::vector<SubmittedSeq> submit_plan_rt(tapid::TapidRuntime& rt,
                                                const step45::BatchPlan& p,
                                                uint32_t expert_hint = 1u) {
    std::vector<SubmittedSeq> out;
    for (const auto& s : p.seqs) {
        SubmittedSeq ss;
        ss.spec = s;
        ss.matrix = step45::make_seq_matrix(p, s);
        tapid::InputBatch b{
            ss.matrix.data(), ss.matrix.size(), s.n_rows, p.n_cols, expert_hint};
        ss.handle = rt.feed(b);
        out.push_back(std::move(ss));
    }
    return out;
}

// Identity witness: terminal TokenId sidecars prove the rows belong to the
// expected request + row position. TapidRuntime::feed auto-increments
// request_id, so the witness checks against handle.request_id (not the plan's
// seq_id — that was the Step-4.5 convention which called SubmitToken directly).
inline bool expect_token_ids_handle(const char* name,
                                    const std::vector<TokenId>& ids,
                                    const SubmittedSeq& ss) {
    const uint64_t rid = ss.handle.request_id;
    if (ids.size() < ss.spec.n_rows) {
        std::printf("    (%s: req %llu token ids=%zu want >= %u)\n", name,
                    (unsigned long long)rid, ids.size(), ss.spec.n_rows);
        return false;
    }
    for (uint32_t r = 0; r < ss.spec.n_rows; r++) {
        const TokenId id = ids[r];
        if (id.seq_id != rid || id.pos != r || id.seq_rows != ss.spec.n_rows) {
            std::printf("    (%s: req %llu row %u token_id={%llu,%u,%u} want {%llu,%u,%u})\n",
                        name, (unsigned long long)rid, r,
                        (unsigned long long)id.seq_id, id.pos, id.seq_rows,
                        (unsigned long long)rid, r, ss.spec.n_rows);
            return false;
        }
    }
    return true;
}

// Payload oracle: each row's n_cols elements must equal expected_local(in).
inline bool expect_payload_local(const char* name,
                                 const std::vector<float>& got, const SubmittedSeq& ss,
                                 uint32_t n_cols) {
    if (got.empty()) {
        std::printf("    (%s: req %llu no result / timeout)\n",
                    name, (unsigned long long)ss.handle.request_id);
        return false;
    }
    for (uint32_t r = 0; r < ss.spec.n_rows; r++) {
        for (uint32_t c = 0; c < n_cols; c++) {
            const float in = ss.matrix[(size_t)r * n_cols + c];
            const float want = expected_local(in);
            const float have = got[(size_t)r * n_cols + c];
            if (have != want) {
                std::printf("    (%s: req %llu row %u col %u got %f want %f [in=%f])\n",
                            name, (unsigned long long)ss.handle.request_id, r, c, have, want, in);
                return false;
            }
        }
    }
    return true;
}

struct GatherCheck { bool payload_ok{true}; bool token_ids_ok{true}; };

inline GatherCheck gather_and_check(tapid::TapidRuntime& rt, const char* name,
                                    const SubmittedSeq& ss, uint32_t n_cols,
                                    std::chrono::milliseconds timeout) {
    GatherCheck out{};
    tapid::OutputBatch ob = rt.gather(ss.handle, timeout);
    if (!ob.ok) {
        std::printf("    (%s: req %llu gather timeout)\n",
                    name, (unsigned long long)ss.handle.request_id);
        out.payload_ok = false;
        out.token_ids_ok = false;
        return out;
    }
    out.payload_ok   = expect_payload_local(name, ob.payload, ss, n_cols);
    out.token_ids_ok = expect_token_ids_handle(name, ob.token_ids, ss);
    return out;
}

// ---------- performance guard (IMPLEMENT §3 U4) ----------

struct PerfCounters {
    std::string commit;
    std::vector<int> gpu_ids;
    std::string gpu_name;
    std::string p2p_summary;
    uint32_t n_requests{0};
    uint32_t rows_per_request{0};
    uint32_t n_cols{0};
    double   wall_ms{0.0};
    double   p50_ms{0.0};
    double   p95_ms{0.0};
    double   rows_per_sec{0.0};
    bool     concurrent_in_flight{false};
};

inline std::string git_commit() {
    char buf[64] = "unknown";
    FILE* p = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (p) { if (fgets(buf, sizeof(buf), p)) buf[std::strcspn(buf, "\n")] = 0; pclose(p); }
    return std::string(buf);
}

inline std::string gpu_name_of(int dev) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) return std::string(prop.name);
    return "unknown";
}

inline std::string p2p_summary_of(const std::vector<int>& gpu_ids) {
    std::string s;
    for (size_t i = 0; i < gpu_ids.size(); i++)
        for (size_t j = 0; j < gpu_ids.size(); j++) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, gpu_ids[i], gpu_ids[j]);
            s += std::to_string(can);
        }
    return s;
}

inline void dump_perf(const PerfCounters& pc) {
    std::printf("[perf] commit=%s gpu=%s ids=", pc.commit.c_str(), pc.gpu_name.c_str());
    for (int g : pc.gpu_ids) std::printf("%d ", g);
    std::printf("p2p=%s reqs=%u rows/req=%u cols=%u wall=%.1fms p50=%.2fms p95=%.2fms rows/s=%.0f in_flight=%d\n",
                pc.p2p_summary.c_str(), pc.n_requests, pc.rows_per_request, pc.n_cols,
                pc.wall_ms, pc.p50_ms, pc.p95_ms, pc.rows_per_sec, (int)pc.concurrent_in_flight);
}

// ---------- harness-only coordination witnesses (scheduler-owner sub-persona) ----------
//
// These use HostScheduler directly (InjectTestCoord / ReadAgentCRQ / ReadAgentRtCfg
// / TriggerHostSignalProbe). They are NOT model-operator assertions — the facade
// pass criteria are enable/disable/update acks + dump_config generation changes.

// Poll the injected CRQ slot until its status reaches `want` (or timeout). Returns
// the matching slot index, or -1 on timeout. Scans slots for one whose type matches.
inline int32_t wait_crq_status(HostScheduler& sched, int dev, CoordType type,
                               CoordStatus want, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        CoordRequestQueue crq{};
        sched.ReadAgentCRQ(dev, crq);
        for (uint32_t i = 0; i < CR_QUEUE_CAPACITY; i++) {
            CoordRequest& r = crq.slots[i];
            const CoordStatus st = r.status.load(cuda::memory_order_acquire);
            if (st == CoordStatus::CR_EMPTY) continue;
            if (r.type == type && st == want) return (int32_t)i;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return -1;
}

// Poll one known CRQ slot until a user[] word matches. The direct-transport
// marker is more stable than terminal status: CoordRequestCleaner may clear
// CR_FULFILLED/CR_CANCELED before the host poll observes it, but it does not
// clear the DirectWriteIntent cookie written into user[1].
inline bool wait_crq_user_word(HostScheduler& sched, int dev, uint32_t slot,
                               uint32_t word, uint32_t want,
                               std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        CoordRequestQueue crq{};
        sched.ReadAgentCRQ(dev, crq);
        const CoordRequest& r = crq.slots[slot % CR_QUEUE_CAPACITY];
        if (word < COORD_USER_WORDS && r.user[word] == want) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    CoordRequestQueue crq{};
    sched.ReadAgentCRQ(dev, crq);
    const uint32_t slot_idx = (uint32_t)(slot % CR_QUEUE_CAPACITY);
    const CoordRequest& r = crq.slots[slot_idx];
    const CoordStatus st = r.status.load(cuda::memory_order_acquire);
    std::printf("    [debug] wait_crq_user_word timeout "
                "(dev=%d slot=%u word=%u want=0x%08x) "
                "status=%u type=%u gen=%u req_dev=%u provider=%u grant_slot=%u "
                "user0=0x%08x user1=0x%08x head=%u tail=%u count=%u\n",
                dev, slot_idx, word, want,
                (uint32_t)st, (uint32_t)r.type, r.generation,
                r.requester_device_id, r.provider_device_id, r.grant_slot_idx,
                r.user[0], r.user[1],
                crq.head.load(cuda::memory_order_relaxed),
                crq.tail.load(cuda::memory_order_relaxed),
                crq.count.load(cuda::memory_order_relaxed));
    if (word >= COORD_USER_WORDS) {
        std::printf("    [debug] requested user word %u >= COORD_USER_WORDS %u\n",
                    word, (uint32_t)COORD_USER_WORDS);
    }
    return false;
}

inline bool coord_direct_count_advanced(HostScheduler& sched, int dev,
                                        uint32_t baseline) {
    const RuntimeConfig rtc = sched.ReadAgentRtCfg(dev);
    return rtc.test_xport_direct_count > baseline;
}

}  // namespace step6p5

#endif  // STEP6P5_HARNESS_CUH
