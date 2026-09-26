// tests/st/core/movement_e2e_test.cu - Phase 5a Step 4.5 Tier-2/3 movement E2E gate.
//
// T2.0 P2P probe + transport branch; T2.1 AFD zig-zag payload/TokenId oracle with
// Mode-P leave-before-return assert; T2.2 cross-device Mode-L traveling-label gate;
// T3.1 cross-device fan-out k=2 re-batch oracle; T3.3 explicit-null-ref empty
// destination. T3.2 covers row-granular ReadyEmitSelector (#34).
//
// Movement substrate under test (issues #30/#31/#32/#35/#36): reception rings +
// sender-local credit mirror, WriteRemote inline-P2P transport, land-!=-run receiver
// admission, boundary lineage trace, Mode-P detector, cross-device Mode-L gate.
//
// Build: make movement-e2e-test ARCH=sm_89 && ./build/movement_e2e_test 0 1 2

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "tapid/pipeline.cuh"
#include "tapid/routed_carrier.cuh"
#include "tapid_e2e_harness.cuh"

using step45::Score;

static Score g_score;
static float* g_segment_test_weights = nullptr;

// Step-4.5 node kinds (mirror of tests/st/core/wheel_e2e_sops.cu — ids only).
static constexpr BlockClass kRegroup     = (BlockClass)23;
static constexpr BlockClass kCombine     = (BlockClass)24;
static constexpr BlockClass kOutput      = (BlockClass)25;
static constexpr BlockClass kRouteToDev1 = (BlockClass)27;
static constexpr BlockClass kRouteToDev0 = (BlockClass)28;
static constexpr BlockClass kRouteFan01  = (BlockClass)29;
static constexpr BlockClass kDevTag      = (BlockClass)30;
static constexpr BlockClass kCombineSeq  = (BlockClass)31;   // #34 per-sequence ReadyEmit
static constexpr BlockClass kSlowDev1    = (BlockClass)32;   // dev1-arm-only SlowIdentity
static constexpr BlockClass kRoutePrefixTwo = (BlockClass)33; // C-EP2: two rows to dev1
static constexpr BlockClass kRouteZeroRows  = (BlockClass)34; // C-EP2: zero rows to dev1
static constexpr BlockClass kStampExpertSegments = (BlockClass)35; // C-EP3 fixture
static constexpr BlockClass kSegmentedCopy = (BlockClass)36; // C-EP3 scheduler gate
static constexpr BlockClass kSegmentedWeightProbe = (BlockClass)37; // C-EP3 weight probe

static constexpr uint32_t kExpertHint = 1u;   // routes every batch to logical dev0
static const std::chrono::milliseconds kFetchTimeout(30000);

// ---------------- programs ----------------

// T2.1/T2.2 AFD zig-zag: dev0 --route--> dev1 tag --route--> dev0 terminal.
// out = 3*(f + 2000) + 10064  (DevTag on dev1 adds 1000*(1+1); affine stage-0 tag).
static SetProgramPayload zigzag_program() {
    Step s[4] = {};
    s[0].node_kind = kRouteToDev1; s[0].next_pc = 1;
    s[0].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[1].node_kind = kDevTag;      s[1].next_pc = 2;
    s[2].node_kind = kRouteToDev0; s[2].next_pc = 3;
    s[2].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[3].node_kind = kOutput;      s[3].next_pc = 3;
    s[3].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 4).build();
}

// T3 re-batch: fan-out k=2 (dev0+dev1) -> regroup -> device tag -> return to dev0 ->
// combine (gather 2, SeqKey sum) -> terminal.
// out = 3*(2f + 3000) + 10064 = 6f + 19064.
static SetProgramPayload rebatch_program() {
    Step s[6] = {};
    s[0].node_kind = kRouteFan01;  s[0].next_pc = 1;
    s[0].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[1].node_kind = kRegroup;     s[1].next_pc = 2;
    s[2].node_kind = kDevTag;      s[2].next_pc = 3;
    s[3].node_kind = kRouteToDev0; s[3].next_pc = 4;
    s[3].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[4].node_kind = kCombine;     s[4].next_pc = 5;
    s[5].node_kind = kOutput;      s[5].next_pc = 5;
    s[5].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 6).build();
}

static SetProgramPayload destination_rows_program(BlockClass route_kind) {
    Step s[3] = {};
    s[0].node_kind = route_kind; s[0].next_pc = 1;
    s[0].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[1].node_kind = kDevTag;   s[1].next_pc = 2;
    s[2].node_kind = kOutput;   s[2].next_pc = 2;
    s[2].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 3).build();
}

static SetProgramPayload segmented_rows_program() {
    Step s[2] = {};
    s[0].node_kind = kStampExpertSegments; s[0].next_pc = 1;
    s[1].node_kind = kSegmentedCopy;       s[1].next_pc = 1;
    s[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 2).build();
}

static SetProgramPayload segmented_weight_program() {
    Step s[2] = {};
    s[0].node_kind = kStampExpertSegments; s[0].next_pc = 1;
    s[1].node_kind = kSegmentedWeightProbe; s[1].next_pc = 1;
    s[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 2).build();
}

// T3.2 (#34): same shape as rebatch but with a SlowIdentity stage skewing the long
// sequence and the per-sequence ReadyEmit combine at the re-gather boundary.
// out = 3*(2f + 3000) + 10064 = 6f + 19064 (SlowIdentity is value-preserving).
static SetProgramPayload rebatch_perseq_program() {
    Step s[7] = {};
    s[0].node_kind = kRouteFan01;  s[0].next_pc = 1;
    s[0].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[1].node_kind = kRegroup;     s[1].next_pc = 2;
    s[2].node_kind = kSlowDev1;    s[2].next_pc = 3;   // only DEV1's arm of rows>=128 is slow
    s[3].node_kind = kDevTag;      s[3].next_pc = 4;
    s[4].node_kind = kRouteToDev0; s[4].next_pc = 5;
    s[4].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[5].node_kind = kCombineSeq;  s[5].next_pc = 6;
    s[6].node_kind = kOutput;      s[6].next_pc = 6;
    s[6].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 7).build();
}

// T3.5 (#188): the terminal per-seq combine emits the raw recombined sum, with no
// trailing affine stage — out = (f + 1000) + (f + 2000) = 2f + 3000.
static SetProgramPayload rebatch_perseq_terminal_program() {
    Step s[5] = {};
    s[0].node_kind = kRouteFan01;  s[0].next_pc = 1;
    s[0].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[1].node_kind = kRegroup;     s[1].next_pc = 2;
    s[2].node_kind = kDevTag;      s[2].next_pc = 3;
    s[3].node_kind = kRouteToDev0; s[3].next_pc = 4;
    s[3].flags = STEP_FLAG_DEVICE_BOUNDARY;
    s[4].node_kind = kCombineSeq;  s[4].next_pc = 4;
    s[4].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 5).build();
}

// ---------------- oracles ----------------

static float expected_zigzag(float f, uint32_t n_cols) {
    const float tagged = f + 2000.0f;   // DevTag on dev1
    return tagged * 3.0f + float(10000u + (n_cols % 997u));
}

static float expected_rebatch(float f, uint32_t n_cols) {
    const float combined = (f + 1000.0f) + (f + 2000.0f);   // dev0 + dev1 branch tags
    return combined * 3.0f + float(10000u + (n_cols % 997u));
}

static float expected_terminal_combine(float f, uint32_t n_cols) {
    (void)n_cols;
    return (f + 1000.0f) + (f + 2000.0f);   // dev0 + dev1 branch tags, no final affine
}

template <typename ExpectFn>
static bool check_rows(const char* name, const std::vector<float>& got,
                       const step45::BatchPlan& p, const step45::SeqSpec& s,
                       ExpectFn expect) {
    if (got.empty()) {
        std::printf("    (%s: seq %llu no result / timeout)\n", name,
                    (unsigned long long)s.seq_id);
        return false;
    }
    for (uint32_t r = 0; r < s.n_rows; r++) {
        for (uint32_t c = 0; c < p.n_cols; c++) {
            const float want = expect(step45::payload(p.request_tag, s.seq_id, r, c), p.n_cols);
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

// ---------------- trace helpers (per-device rings; rounds compare within one ring) ----

static std::vector<IssueTraceRecord> read_dev_trace(HostScheduler& rt, int dev) {
    std::vector<IssueTraceRecord> buf(N_TRACE);
    const uint32_t n = rt.ReadAgentTrace(dev, buf.data(), N_TRACE);
    buf.resize(n);
    return buf;
}

static int find_round(const std::vector<IssueTraceRecord>& tr, TraceEvent ev,
                      uint32_t batch_id, int after_round = -1) {
    int best = -1;
    for (const auto& r : tr) {
        if (r.event != ev || r.batch_id != batch_id) continue;
        if ((int)r.round <= after_round) continue;
        if (best < 0 || (int)r.round < best) best = (int)r.round;
    }
    return best;
}

static int find_last_round(const std::vector<IssueTraceRecord>& tr, TraceEvent ev,
                           uint32_t batch_id) {
    int best = -1;
    for (const auto& r : tr) {
        if (r.event == ev && r.batch_id == batch_id && (int)r.round > best)
            best = (int)r.round;
    }
    return best;
}

static int find_issue_round(const std::vector<IssueTraceRecord>& tr,
                            uint32_t batch_id, uint32_t pc) {
    for (const auto& r : tr) {
        if (r.event == TraceEvent::Issue && r.batch_id == batch_id && r.pc == pc)
            return (int)r.round;
    }
    return -1;
}

// ---------------- T2.0 P2P probe ----------------

static bool t20_probe_p2p(const int* gpu_ids) {
    std::printf("-- T2.0 P2P matrix + transport branch probe --\n");
    bool any_p2p = false, all_pairs = true, ok = true;
    for (int i = 0; i < (int)MAX_DEVICES; i++) {
        if (cudaSetDevice(gpu_ids[i]) != cudaSuccess) { ok = false; all_pairs = false; continue; }
        for (int j = 0; j < (int)MAX_DEVICES; j++) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, gpu_ids[i], gpu_ids[j]) != cudaSuccess) {
                ok = false; all_pairs = false; continue;
            }
            std::printf("    p2p logical gpu%d(phys %d)->gpu%d(phys %d) = %d\n",
                        i, gpu_ids[i], j, gpu_ids[j], can);
            any_p2p = any_p2p || (can != 0);
            all_pairs = all_pairs && (can != 0);
        }
    }
    const char* branch = any_p2p ? "WriteRemoteInlineP2P" : "WriteRemoteStagedDMA";
    std::printf("    transport_branch=%s all_pairs_p2p=%u\n", branch, all_pairs ? 1u : 0u);
    g_score.report("T2.0a P2P queries completed", ok);
    g_score.report("T2.0b transport branch selected", branch[0] != '\0');
    if (all_pairs) {
        g_score.report("T2.0c all selected device pairs support inline P2P", true);
    } else {
        std::printf("  [PENDING] T2.0c staged-DMA branch required for at least one pair\n");
    }
    return ok && all_pairs;   // inline branch is the only implemented transport (#30)
}

// ---------------- T2.1 AFD zig-zag + Mode P ----------------

static void t21_zigzag_mode_p(HostScheduler& rt) {
    std::printf("-- T2.1 AFD zig-zag dev0->dev1->dev0 (Mode P) --\n");
    g_score.report("T2.1a install zig-zag program",
                   rt.set_program(zigzag_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    g_score.report("T2.1b sched_mode := P",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::P) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    // A = multi-tile batch (traced), B = small follow-up admitted at A's leaving boundary.
    step45::BatchPlan a{1u, {step45::SeqSpec{2101u, 2u * (uint32_t)ROW_DIM_PER_BLOCK + 5u}}};
    step45::BatchPlan b{2u, {step45::SeqSpec{2102u, 3u}}};
    step45::submit_plan(rt, a, kExpertHint);
    step45::submit_plan(rt, b, kExpertHint);

    // Two-witness fetch (#29): payload identity AND terminal TokenId sidecar.
    std::vector<float> got_a;
    std::vector<TokenId> ids_a;
    uint32_t rows_a = 0;
    uint32_t cols_a = 0;
    const bool fetched_a = rt.FetchResultWithTokenIds(
        2101u, got_a, ids_a, rows_a, cols_a, kFetchTimeout);
    TensorResult got_b = rt.FetchResult(2102u, kFetchTimeout);

    const bool t21c_ok = fetched_a &&
                         check_rows("T2.1", got_a, a, a.seqs[0], expected_zigzag) &&
                         check_rows("T2.1", got_b.payload, b, b.seqs[0], expected_zigzag);
    g_score.report("T2.1c zig-zag payload exact (3(f+2000)+10064, cross-device path tag)", t21c_ok);
    if (!t21c_ok) {
        for (int d = 0; d < 2; d++) {
            const auto tr = read_dev_trace(rt, d);
            std::printf("    dev%d trace (%zu records):\n", d, tr.size());
            for (const auto& r : tr) {
                std::printf("      round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u "
                            "src=%u sink=%u free=%u->%u sdev=%u ddev=%u\n",
                            r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id,
                            r.node_kind, r.source_dblock, r.sink_dblock,
                            r.free_before, r.free_after, r.src_device, r.dst_device);
            }
            std::printf("    dev%d work blocks:\n", d);
            for (uint32_t slab = 0; slab < (uint32_t)MAX_WORK_POOL_TOTAL; slab++) {
                const auto wb = rt.ReadAgentWorkDebug(d, slab);
                std::printf("      work[%u] st=%u pc=%u req=%llu rows=%u bound=%u\n",
                            slab, (unsigned)wb.status, wb.pc,
                            (unsigned long long)wb.request_id, wb.token_row_n, wb.bound);
            }
        }
    }

    bool ids_ok = fetched_a && ids_a.size() >= a.seqs[0].n_rows;
    if (ids_ok) {
        for (uint32_t r = 0; r < a.seqs[0].n_rows; r++) {
            if (ids_a[r].seq_id != 2101u || ids_a[r].pos != r) {
                std::printf("    (TokenId witness: row %u got {%llu,%u})\n", r,
                            (unsigned long long)ids_a[r].seq_id, ids_a[r].pos);
                ids_ok = false;
                break;
            }
        }
    } else {
        std::printf("    (TokenId witness: fetched=%d ids=%zu want>=%u)\n",
                    (int)fetched_a, ids_a.size(), a.seqs[0].n_rows);
    }
    g_score.report("T2.1d TokenId sidecar witness at terminal (#29/#38)", ids_ok);

    // Boundary lineage (#32), per-device rings.
    const auto tr0 = read_dev_trace(rt, 0);
    const auto tr1 = read_dev_trace(rt, 1);
    const int leave0  = find_round(tr0, TraceEvent::BoundaryLeave, 2101u);
    const int arrive1 = find_round(tr1, TraceEvent::BoundaryArrive, 2101u);
    const int leave1  = find_round(tr1, TraceEvent::BoundaryLeave, 2101u);
    const int arrive0 = find_round(tr0, TraceEvent::BoundaryArrive, 2101u);
    const int term0   = find_round(tr0, TraceEvent::Terminal, 2101u);
    g_score.report("T2.1e boundary chain leave(d0)->arrive(d1)->leave(d1)->arrive(d0)->terminal(d0)",
                   leave0 >= 0 && arrive1 >= 0 && leave1 > arrive1 &&
                   arrive0 > leave0 && term0 > arrive0);

    // Mode-P detector (#35): B admitted after A's leaving-boundary ISSUE (D2.14 allows
    // admission before physical departure) and before A's return arrival on dev0.
    const int a_route_issue = find_issue_round(tr0, 2101u, 0u);
    const int b_admit       = find_round(tr0, TraceEvent::BudgetAdmit, 2102u);
    g_score.report("T2.1f Mode P admits next batch after leave, before return",
                   a_route_issue >= 0 && b_admit > a_route_issue &&
                   arrive0 >= 0 && b_admit < arrive0);

    g_score.report("T2.1g budgets restored on dev0+dev1",
                   step45::assert_budget_restored(rt, 0) &&
                   step45::assert_budget_restored(rt, 1));
}

// ---------------- T2.2 cross-device Mode L ----------------

static void t22_cross_device_mode_l(HostScheduler& rt) {
    std::printf("-- T2.2 cross-device Mode-L traveling-label gate --\n");
    g_score.report("T2.2a sched_mode := L",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::L) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    step45::BatchPlan a{3u, {step45::SeqSpec{2201u, 2u * (uint32_t)ROW_DIM_PER_BLOCK}}};
    step45::BatchPlan b{4u, {step45::SeqSpec{2202u, 3u}}};
    step45::submit_plan(rt, a, kExpertHint);
    step45::submit_plan(rt, b, kExpertHint);

    TensorResult got_a = rt.FetchResult(2201u, kFetchTimeout);
    TensorResult got_b = rt.FetchResult(2202u, kFetchTimeout);
    g_score.report("T2.2b Mode L values exact across the boundary",
                   check_rows("T2.2", got_a.payload, a, a.seqs[0], expected_zigzag) &&
                   check_rows("T2.2", got_b.payload, b, b.seqs[0], expected_zigzag));

    // #36: origin gate holds through the remote leg — B's admission on dev0 comes only
    // after A's terminal there (traveling label = request_id/TokenId.seq_id).
    const auto tr0 = read_dev_trace(rt, 0);
    const int a_term  = find_round(tr0, TraceEvent::Terminal, 2201u);
    const int b_admit = find_round(tr0, TraceEvent::BudgetAdmit, 2202u);
    g_score.report("T2.2c no foreign admission until traced batch's terminal (#36)",
                   a_term >= 0 && b_admit > a_term);

    g_score.report("T2.2d sched_mode := T (restore)",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::T) ==
                       HostCommandResult::Ok);
}

// ---------------- T3 re-batch ----------------

static void t3_rebatch(HostScheduler& rt) {
    std::printf("-- T3 cross-device fan-out k=2 re-batch --\n");
    g_score.report("T3.1a install re-batch program",
                   rt.set_program(rebatch_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);
    const uint32_t rel20_before = rt.ReadAgentRecvReleased(2, 0);
    const uint32_t rel21_before = rt.ReadAgentRecvReleased(2, 1);

    // Ragged corpus: singleton, tile-1, multi-tile+1 (sequential submits keep ring
    // pressure bounded at depth N_RECV_RING_DEPTH per (receiver,sender) pair).
    step45::BatchPlan p{5u, {step45::SeqSpec{3101u, 1u},
                             step45::SeqSpec{3102u, (uint32_t)ROW_DIM_PER_BLOCK - 1u},
                             step45::SeqSpec{3103u, 2u * (uint32_t)ROW_DIM_PER_BLOCK + 1u}}};
    step45::submit_plan(rt, p, kExpertHint);

    bool ok = true;
    for (auto it = p.seqs.rbegin(); it != p.seqs.rend(); ++it) {   // OOO fetch
        TensorResult got = rt.FetchResult(it->seq_id, kFetchTimeout);
        ok = check_rows("T3.1", got.payload, p, *it, expected_rebatch) && ok;
    }
    g_score.report("T3.1b k=2 dispatch/regroup/tag/return/combine exact (6f+19064, OOO fetch)", ok);
    if (!ok) {
        for (int d = 0; d < 2; d++) {
            const auto tr = read_dev_trace(rt, d);
            std::printf("    dev%d trace (%zu records, first 120):\n", d, tr.size());
            size_t n_print = tr.size() < 120 ? tr.size() : 120;
            for (size_t i = 0; i < n_print; i++) {
                const auto& r = tr[i];
                std::printf("      round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u "
                            "src=%u sink=%u free=%u->%u sdev=%u ddev=%u\n",
                            r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id,
                            r.node_kind, r.source_dblock, r.sink_dblock,
                            r.free_before, r.free_after, r.src_device, r.dst_device);
            }
            std::printf("    dev%d work blocks (free=%u):\n", d, rt.ReadAgentWorkPoolFree(d));
            for (uint32_t slab = 0; slab < (uint32_t)MAX_WORK_POOL_TOTAL; slab++) {
                const auto wb = rt.ReadAgentWorkDebug(d, slab);
                std::printf("      work[%u] st=%u pc=%u req=%llu rows=%u bound=%u\n",
                            slab, (unsigned)wb.status, wb.pc,
                            (unsigned long long)wb.request_id, wb.token_row_n, wb.bound);
            }
        }
    }

    // Landing lineage: each seq crossed to dev1 and returned.
    const auto tr0 = read_dev_trace(rt, 0);
    const auto tr1 = read_dev_trace(rt, 1);
    bool lineage = true;
    for (const auto& s : p.seqs) {
        const uint32_t bid = (uint32_t)s.seq_id;
        lineage = lineage &&
                  find_round(tr1, TraceEvent::BoundaryArrive, bid) >= 0 &&   // fan-out arm
                  find_round(tr1, TraceEvent::BoundaryLeave, bid) >= 0 &&    // return arm
                  find_round(tr0, TraceEvent::Terminal, bid) >= 0;
    }
    g_score.report("T3.1c boundary lineage present per sequence (fan-out + return)", lineage);

    g_score.report("T3.1d budgets restored on dev0+dev1",
                   step45::assert_budget_restored(rt, 0) &&
                   step45::assert_budget_restored(rt, 1));

    // T3.3 (explicit-null-ref flavor): dev2 is NOT in any route mask — its reception
    // rings must be untouched (no phantom claim, no expected==finished==0 cleanup path).
    const bool dev2_untouched =
        rt.ReadAgentRecvReleased(2, 0) == rel20_before &&
        rt.ReadAgentRecvReleased(2, 1) == rel21_before &&
        rt.ReadAgentWorkPoolFree(2) == (uint32_t)N_WORK_SLABS;
    g_score.report("T3.3 unmasked destination is an explicit null ref; dev2 untouched",
                   dev2_untouched);

}

// ---------------- T3.3b C-EP2 dynamic destination rows ----------------

static bool check_destination_prefix(const char* name, const TensorResult& got,
                                     const step45::BatchPlan& p,
                                     const step45::SeqSpec& seq,
                                     uint32_t expected_rows) {
    if (!got.ok || got.rows != expected_rows || got.cols != p.n_cols ||
        got.payload.size() != (size_t)expected_rows * p.n_cols) {
        std::printf("    (%s: shape %ux%u, payload=%zu, expected %ux%u)\n",
                    name, got.rows, got.cols, got.payload.size(), expected_rows, p.n_cols);
        return false;
    }
    for (uint32_t r = 0; r < expected_rows; r++) {
        for (uint32_t c = 0; c < p.n_cols; c++) {
            const float want = expected_zigzag(
                step45::payload(p.request_tag, seq.seq_id, r, c), p.n_cols);
            if (got.payload[(size_t)r * p.n_cols + c] != want) {
                std::printf("    (%s: row %u col %u got %f want %f)\n",
                            name, r, c, got.payload[(size_t)r * p.n_cols + c], want);
                return false;
            }
        }
    }
    return true;
}

static void t33_destination_row_counts(HostScheduler& rt) {
    std::printf("-- T3.3b C-EP2 per-destination row counts --\n");
    const step45::BatchPlan four_rows{8u, {step45::SeqSpec{3301u, 4u}}};
    g_score.report("T3.3b.1 install partial remote fan-out program",
                   rt.set_program(destination_rows_program(kRoutePrefixTwo),
                                 std::chrono::milliseconds(10000)) == HostCommandResult::Ok);
    step45::submit_plan(rt, four_rows, 0u);
    const TensorResult two_rows = rt.FetchResult(3301u, kFetchTimeout);
    g_score.report("T3.3b.2 remote destination reports its emitted row count",
                   check_destination_prefix("T3.3b two rows", two_rows,
                                            four_rows, four_rows.seqs[0], 2u));

    const step45::BatchPlan zero_rows{9u, {step45::SeqSpec{3302u, 4u}}};
    const uint32_t released_before = rt.ReadAgentRecvReleased(1, 0);
    g_score.report("T3.3b.3 install declared zero-row destination program",
                   rt.set_program(destination_rows_program(kRouteZeroRows),
                                 std::chrono::milliseconds(10000)) == HostCommandResult::Ok);
    step45::submit_plan(rt, zero_rows, 0u);
    bool zero_destination_released = false;
    for (uint32_t poll = 0; poll < 500u && !zero_destination_released; poll++) {
        zero_destination_released = rt.ReadAgentRecvReleased(1, 0) > released_before;
        if (!zero_destination_released) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    g_score.report("T3.3b.4 zero-row destination is published then releases its receive slot",
                   zero_destination_released);
    g_score.report("T3.3b.5 work budgets restored after nonzero and zero-row fan-out",
                   step45::assert_budget_restored(rt, 0) &&
                       step45::assert_budget_restored(rt, 1));
}

// ---------------- C-EP3 segment-aware scheduler gate ----------------

static void t34_segmented_scheduler(HostScheduler& rt) {
    constexpr uint32_t kSegments = 258u;
    constexpr uint64_t kRequest = 3401u;
    std::printf("-- C-EP3 258-segment issuer/worker gate --\n");
    g_score.report("C-EP3.1 install segment fixture program",
                   rt.set_program(segmented_rows_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::BatchPlan p{8u, {step45::SeqSpec{kRequest, kSegments}}};
    step45::submit_plan(rt, p, kExpertHint);
    TensorResult got = rt.FetchResult(kRequest, kFetchTimeout);
    const bool exact = check_rows("C-EP3", got.payload, p, p.seqs[0],
                                  [](float value, uint32_t) { return value; });
    g_score.report("C-EP3.2 258 sorted segments copy exactly through capped list buckets",
                   exact);

    constexpr uint32_t kBoundExperts = (uint32_t)MAX_EXPERTS_PER_LAYER + 1u;
    std::vector<float> host_weights(kBoundExperts);
    for (uint32_t expert = 0u; expert < kBoundExperts; ++expert)
        host_weights[expert] = (float)(expert + 1u);
    float* device_weights = nullptr;
    cudaSetDevice(0);
    bool bound = cudaMalloc(&device_weights,
                            host_weights.size() * sizeof(float)) == cudaSuccess &&
                 cudaMemcpy(device_weights, host_weights.data(),
                            host_weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice) == cudaSuccess;
    ExpertWeightTable table{};
    std::memset(table.local_slot, 0xFF, sizeof(table.local_slot));
    for (uint32_t expert = 0u; expert < kBoundExperts; ++expert) {
        table.local_slot[0][expert] = (uint16_t)expert;
        const uint64_t ptr = (uint64_t)(uintptr_t)(device_weights + expert);
        table.entry[expert] = ExpertWeightEntry{ptr, ptr, DType::F32};
    }
    bound = bound && rt.BindExpertWeights(0, table, std::chrono::milliseconds(10000));
    g_segment_test_weights = device_weights;
    g_score.report("C-EP3.3 bind per-expert test weights", bound);
    if (!bound) return;

    g_score.report("C-EP3.4 install segmented weight-probe program",
                   rt.set_program(segmented_weight_program(),
                                  std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    constexpr uint64_t kWeightRequest = 3402u;
    step45::submit_plan(rt, step45::BatchPlan{9u, {step45::SeqSpec{kWeightRequest,
                                                                   kSegments}}},
                        kExpertHint);
    TensorResult weighted = rt.FetchResult(kWeightRequest, kFetchTimeout);
    bool weights_ok = weighted.payload.size() ==
                      (size_t)kSegments * 64u;
    for (uint32_t row = 0u; weights_ok && row < kSegments; ++row) {
        const float scale = row == (uint32_t)EXPERT_SELF ? 1.0f : (float)(row + 1u);
        for (uint32_t col = 0u; col < 64u; ++col) {
            const float want = step45::payload(9u, kWeightRequest, row, col) * scale;
            const float have = weighted.payload[(size_t)row * 64u + col];
            if (have != want) {
                std::printf("    (C-EP3 weight mismatch row %u col %u got %f want %f)\n",
                            row, col, have, want);
                weights_ok = false;
                break;
            }
        }
    }
    g_score.report("C-EP3.5 each segment resolves its own table weights and SELF copies source",
                   weights_ok);
}

// ---------------- T3.2 per-sequence ReadyEmit (#34) ----------------

static void t32_perseq_ready_emit(HostScheduler& rt) {
    std::printf("-- T3.2 mixed-sequence per-sequence ReadyEmit (#34) --\n");
    g_score.report("T3.2a install per-seq re-batch program",
                   rt.set_program(rebatch_perseq_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    // A short+fast, B long (rows >= 128 hit the 400 ms SlowIdentity branch on BOTH of
    // its fan-out arms) — both pour into the SAME combine window on dev0.
    step45::BatchPlan a{6u, {step45::SeqSpec{3201u, 8u}}};
    step45::BatchPlan b{7u, {step45::SeqSpec{3202u, (uint32_t)ROW_DIM_PER_BLOCK + 72u}}};
    // D2.10a rotation-aware geometry (issue #64): with per-issue +1 worker-base
    // rotation and FIFO per-worker queues, the issue AFTER B's would place its
    // job_id-0 exactly behind B's sleeping stripe (B's tile1). Lead with a
    // sacrificial fast sequence S so, on each device, S takes base b, B's tiles
    // take b+1/b+2 (sleeper at b+2), and A lands at b+3 on an idle worker. S is
    // not asserted; it only absorbs the colliding rotation slot.
    step45::BatchPlan s{5u, {step45::SeqSpec{3200u, 8u}}};
    // B first, with narrow headroom: B's FAST (dev0) arm must be placed in the combine
    // window before A drains, while B's DEV1 slow tile is still travelling. The sleep
    // only CONSTRUCTS the scenario — every assertion below reads trace order (§2.3 rule).
    step45::submit_plan(rt, s, kExpertHint);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    step45::submit_plan(rt, b, kExpertHint);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    step45::submit_plan(rt, a, kExpertHint);
    // Drain the sacrificial sequence so its terminal block is released.
    (void)rt.FetchResult(3200u, kFetchTimeout);

    std::vector<float> got_a;
    std::vector<TokenId> ids_a;
    uint32_t rows_a = 0;
    uint32_t cols_a = 0;
    const bool fetched_a = rt.FetchResultWithTokenIds(
        3201u, got_a, ids_a, rows_a, cols_a, kFetchTimeout);
    TensorResult got_b = rt.FetchResult(3202u, kFetchTimeout);
    g_score.report("T3.2b per-seq combine values exact (6f+19064, both sequences)",
                   fetched_a &&
                   check_rows("T3.2", got_a, a, a.seqs[0], expected_rebatch) &&
                   check_rows("T3.2", got_b.payload, b, b.seqs[0], expected_rebatch));

    bool ids_ok = fetched_a && ids_a.size() >= a.seqs[0].n_rows;
    if (ids_ok) {
        for (uint32_t r = 0; r < a.seqs[0].n_rows; r++) {
            if (ids_a[r].seq_id != 3201u || ids_a[r].pos != r ||
                ids_a[r].seq_rows != a.seqs[0].n_rows) {
                std::printf("    (witness: row %u got {%llu,%u,%u})\n", r,
                            (unsigned long long)ids_a[r].seq_id, ids_a[r].pos,
                            ids_a[r].seq_rows);
                ids_ok = false;
                break;
            }
        }
    }
    g_score.report("T3.2c TokenId witness incl. seq_rows through the emit permutation", ids_ok);

    // NOTE: T3.2d/e are flaky and have been since before the dtype work -- measured 1 pass
    // in 3 at 5f7bf25. Ordering by trace append position instead of round was tried and made
    // it strictly worse (0 in 3): the ring's atomic index serialises WRITES, not causality,
    // so cross-daemon records can still invert. Left on the original round comparison; the
    // real fix is a causal signal, tracked separately.
    const auto tr0 = read_dev_trace(rt, 0);
    const int a_emit = find_round(tr0, TraceEvent::ReadyEmit, 3201u);
    const int b_emit = find_round(tr0, TraceEvent::ReadyEmit, 3202u);
    const int b_first_arrive = find_round(tr0, TraceEvent::BoundaryArrive, 3202u);
    const int b_last_arrive = find_last_round(tr0, TraceEvent::BoundaryArrive, 3202u);
    g_score.report("T3.2d fast sequence's cohort emits before the slow sequence's (per-seq fire)",
                   a_emit >= 0 && b_emit >= 0 && a_emit < b_emit);
    // The D3.6 discriminant: A leaves the SHARED window while B's rows are still
    // travelling — never a whole-block fire on the mixed sink.
    bool same_window = false;
    for (const auto& r : tr0) {
        if (r.event == TraceEvent::ReadyEmit && r.batch_id == 3202u) {
            for (const auto& q : tr0) {
                if (q.event == TraceEvent::ReadyEmit && q.batch_id == 3201u &&
                    q.source_dblock == r.source_dblock) {
                    same_window = true;
                }
            }
        }
    }
    g_score.report("T3.2e mixed sink: same combine window, fast emit precedes slow arrival",
                   same_window && b_first_arrive >= 0 && b_first_arrive < a_emit &&
                   b_last_arrive >= 0 && a_emit < b_last_arrive);

    g_score.report("T3.2f budgets restored (window closed) on dev0+dev1",
                   step45::assert_budget_restored(rt, 0) &&
                   step45::assert_budget_restored(rt, 1));
    if (a_emit < 0 || b_emit < 0) {
        size_t n_print = tr0.size() < 80 ? tr0.size() : 80;
        for (size_t i = 0; i < n_print; i++) {
            const auto& r = tr0[i];
            std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u src=%u sink=%u\n",
                        r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id,
                        r.source_dblock, r.sink_dblock);
        }
        for (int d = 0; d < 2; d++) {
            std::printf("    dev%d work blocks (free=%u):\n", d, rt.ReadAgentWorkPoolFree(d));
            for (uint32_t slab = 0; slab < (uint32_t)MAX_WORK_POOL_TOTAL; slab++) {
                const auto wb = rt.ReadAgentWorkDebug(d, slab);
                std::printf("      work[%u] st=%u pc=%u req=%llu rows=%u bound=%u\n",
                            slab, (unsigned)wb.status, wb.pc,
                            (unsigned long long)wb.request_id, wb.token_row_n, wb.bound);
            }
        }
    }
}

// ---------------- T3.5 terminal combine EmitPerSequence, sequential requests ----------------

// Issue #188 regression: when the per-sequence combine EMIT is the TERMINAL program
// step (the terminal flag lowers onto core_ep_combine in the real G2.1 prefix
// programs), its retained window sink must be handed back to the window in the SBW
// terminal cleanup. The pre-fix bug left the window stuck in WIN_EMIT, so the SECOND
// sequential request's arrivals gated on it forever and the fetch timed out.
static void t35_terminal_combine_sequential(HostScheduler& rt) {
    std::printf("-- T3.5 terminal combine EmitPerSequence, sequential requests (#188) --\n");
    g_score.report("T3.5a install terminal-combine program",
                   rt.set_program(rebatch_perseq_terminal_program(),
                                  std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    // Two strictly sequential requests: each is a single sequence whose k=2 fan-out
    // contributions recombine at the terminal combine. The second must reopen a fresh
    // window after the first's drained window closes — the pre-fix stall happens here.
    step45::BatchPlan a{8u, {step45::SeqSpec{3501u, 8u}}};
    step45::BatchPlan b{9u, {step45::SeqSpec{3502u, 65u}}};
    step45::submit_plan(rt, a, kExpertHint);
    TensorResult got_a = rt.FetchResult(3501u, kFetchTimeout);
    step45::submit_plan(rt, b, kExpertHint);
    TensorResult got_b = rt.FetchResult(3502u, kFetchTimeout);

    const bool a_ok = check_rows("T3.5", got_a.payload, a, a.seqs[0],
                                 expected_terminal_combine);
    const bool b_ok = check_rows("T3.5", got_b.payload, b, b.seqs[0],
                                 expected_terminal_combine);
    g_score.report("T3.5b terminal combine emits both sequential requests (2f+3000)",
                   a_ok && b_ok);
    g_score.report("T3.5c budgets restored (window closed) on dev0+dev1",
                   step45::assert_budget_restored(rt, 0) &&
                       step45::assert_budget_restored(rt, 1));

    if (!a_ok || !b_ok) {
        for (int d = 0; d < 2; d++) {
            std::printf("    dev%d work blocks (free=%u):\n", d,
                        rt.ReadAgentWorkPoolFree(d));
            for (uint32_t slab = 0; slab < (uint32_t)MAX_WORK_POOL_TOTAL; slab++) {
                const auto wb = rt.ReadAgentWorkDebug(d, slab);
                std::printf("      work[%u] st=%u pc=%u req=%llu rows=%u bound=%u\n",
                            slab, (unsigned)wb.status, wb.pc,
                            (unsigned long long)wb.request_id, wb.token_row_n, wb.bound);
            }
        }
    }
}

// ---------------- main ----------------

int main(int argc, char** argv)
{
    std::printf("=== Phase 5a Step 4.5 - Tier 2/3 movement E2E gate ===\n");
    std::printf("    (N_WORK_SLABS=%u + %u recv-ring slots, ring depth %u)\n",
                (unsigned)N_WORK_SLABS, (unsigned)MAX_RECV_SLABS, (unsigned)N_RECV_RING_DEPTH);

    int ndev = 0;
    cudaError_t count_err = cudaGetDeviceCount(&ndev);
    if (count_err != cudaSuccess || ndev < (int)MAX_DEVICES) {
        std::printf("[SKIP] needs %d CUDA devices (found %d, err=%s) - run on GPU node.\n",
                    (int)MAX_DEVICES, ndev, cudaGetErrorString(count_err));
        return 0;
    }

    int gpu_ids[MAX_DEVICES];
    int gi = 0;
    for (int a = 1; a < argc && gi < (int)MAX_DEVICES; a++) gpu_ids[gi++] = std::atoi(argv[a]);
    // Fill unspecified slots with device ids NOT already chosen. `gpu_ids[gi] = gi` looks
    // equivalent and is, only while the caller passes 0..n-1: `1 2 3` yielded {1,2,3,3}, and
    // a device cannot peer with itself, so cudaDeviceCanAccessPeer(3,3) returned 0 and the
    // P2P probe blocked every case behind it while printing perfectly healthy pairs first.
    for (int next = 0; gi < (int)MAX_DEVICES && next < 4096; next++) {
        bool used = false;
        for (int k = 0; k < gi; k++) used = used || (gpu_ids[k] == next);
        if (!used) gpu_ids[gi++] = next;
    }

    const bool inline_p2p = t20_probe_p2p(gpu_ids);
    if (!inline_p2p) {
        std::printf("  [BLOCKED] T2.1+ need the inline P2P branch on this node "
                    "(staged-DMA fallback is issue #30's remaining branch)\n");
        g_score.blocked += 5;
        std::printf("=== movement e2e gate: %d passed, %d failed, %d blocked ===\n",
                    g_score.pass, g_score.fail, g_score.blocked);
        return g_score.fail == 0 ? 0 : 1;
    }

    HostScheduler rt;
    if (!rt.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        std::printf("[FAIL] HostScheduler::Initialize\n");
        return 1;
    }
    rt.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    // Deterministic routing for the movement gates: disable hotspot expert migration.
    rt.update_config(ConfigField::HotspotSbThreshold, 0xFFFFFFFFu);

    t21_zigzag_mode_p(rt);
    t22_cross_device_mode_l(rt);
    t3_rebatch(rt);
    t33_destination_row_counts(rt);
    t34_segmented_scheduler(rt);
    t32_perseq_ready_emit(rt);
    t35_terminal_combine_sequential(rt);

    rt.Shutdown();
    if (g_segment_test_weights != nullptr) {
        cudaSetDevice(0);
        cudaFree(g_segment_test_weights);
        g_segment_test_weights = nullptr;
    }
    std::printf("=== movement e2e gate: %d passed, %d failed, %d blocked ===\n",
                g_score.pass, g_score.fail, g_score.blocked);
    return g_score.fail == 0 ? 0 : 1;
}
