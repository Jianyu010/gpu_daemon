// tests/st/core/wheel_e2e_test.cu — Phase 5a · Step 4.5 Tier-1 two-wheel E2E gate
// (DESIGN_step4p5 §2.4 Tier 1; IMPLEMENT "Tier 1 Test Cases").
//
// Single-GPU-set binary (uses MAX_DEVICES logical devices like all phase gates, but
// all Tier-1 activity is single-device: expert_hint routes every batch to one card).
//
//   T1.1 straight pipeline — variable-size sequences (ragged corpus), per-row-unique
//        exact payloads, out-of-order fetch; StageAffineTag chain catches skipped /
//        duplicated / reordered stages and wrong pc (out = 27f + 160832).
//   T1.3 multi-frontier modes — SlowIdentity churn under Mode T (auto-adaptive fill +
//        no-starvation drain), Mode L traced single-batch contiguity; budgets restored.
//   T1.4 pipeline concurrency — budget-ledger concurrency ceiling under one active
//        program; quiesced program swap.
//   T1.2 local dispatch–combine — BulkByDevice k=2 WriteLocal, regroup,
//        branch sum, and terminal output checked by an exact oracle.
//
// Build: make wheel-e2e-test ARCH=sm_89 && ./build/wheel_e2e_test <gpu ids>
// (single-shot nvcc, -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9)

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
#include "tapid_e2e_harness.cuh"

using step45::Score;

static Score g_score;

// Step-4.5 node kinds (mirror of tests/st/core/wheel_e2e_sops.cu — ids only, no SOP access).
static constexpr BlockClass kStraight      = (BlockClass)20;
static constexpr BlockClass kLocalDispatch = (BlockClass)21;
static constexpr BlockClass kRegroup       = (BlockClass)23;
static constexpr BlockClass kCombine       = (BlockClass)24;
static constexpr BlockClass kOutput        = (BlockClass)25;
static constexpr BlockClass kSlowStage     = (BlockClass)26;

// ---------------- programs ----------------

// T1.1/T1.4: Straight(RowStripe+FullBarrier) -> Output TERMINAL.
// StageAffineTag applications: stage_idx {0,1} then {0} => out = 27f + 160832.
static SetProgramPayload straight_program() {
    Step s[2] = {};
    s[0].node_kind = kStraight; s[0].layer_idx = 0; s[0].next_pc = 1;
    s[1].node_kind = kOutput;   s[1].layer_idx = 0; s[1].next_pc = 1;
    s[1].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 2).build();
}

// T1.3: SlowStage(pc0, row-threshold delay) -> Straight(pc1) -> Output(pc2 TERMINAL).
// A multi-stripe batch stalls at pc0; short batches run fast — READY-frontier churn.
static SetProgramPayload slow_program() {
    Step s[3] = {};
    s[0].node_kind = kSlowStage; s[0].layer_idx = 0; s[0].next_pc = 1;
    s[1].node_kind = kStraight;  s[1].layer_idx = 0; s[1].next_pc = 2;
    s[2].node_kind = kOutput;    s[2].layer_idx = 0; s[2].next_pc = 2;
    s[2].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 3).build();
}

// T1.2: LocalDispatch -> Regroup -> Output(DeviceTag-analog) -> Combine -> Output TERMINAL.
static SetProgramPayload local_dispatch_program() {
    Step s[5] = {};
    s[0].node_kind = kLocalDispatch; s[0].next_pc = 1;
    s[1].node_kind = kRegroup;       s[1].next_pc = 2;
    s[2].node_kind = kOutput;        s[2].next_pc = 3;
    s[3].node_kind = kCombine;       s[3].next_pc = 4;
    s[4].node_kind = kOutput;        s[4].next_pc = 4;
    s[4].flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    return tapid::PipelineBuilder{}.set_entry_pc(0).add_flat_tail(s, 5).build();
}

// SlowIdentity is value-preserving, so the slow program applies the same affine
// chain as the straight program: {0,1} then {0}.
static const std::vector<uint32_t> kStraightStages = {0u, 1u, 0u};

static constexpr uint32_t kExpertHint = 1u;
static const std::chrono::milliseconds kFetchTimeout(30000);

// ---------------- T1.1 ----------------

static void t11_straight(HostScheduler& rt) {
    std::printf("-- T1.1 straight pipeline: variable-size sequences + identity oracle --\n");
    g_score.report("T1.1a install Straight->Output program",
                   rt.set_program(straight_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    const auto plans = step45::ragged_corpus((uint32_t)ROW_DIM_PER_BLOCK, /*seq_base=*/1100u);
    for (const auto& p : plans) step45::submit_plan(rt, p, kExpertHint);

    bool payload_ok = true;
    bool token_ids_ok = true;
    for (auto it = plans.rbegin(); it != plans.rend(); ++it) {   // out-of-order across plans too
        const auto res = step45::fetch_and_check_reverse_with_token_ids(
            "T1.1", rt, *it, kStraightStages, kFetchTimeout);
        payload_ok = res.payload_ok && payload_ok;
        token_ids_ok = res.token_ids_ok && token_ids_ok;
    }
    g_score.report("T1.1b ragged corpus pairing + computation (27f+160832, exact, OOO fetch)",
                   payload_ok);
    g_score.report("T1.1c TokenId sidecar witness at terminal (#29/#38)", token_ids_ok);

    g_score.report("T1.1d budget restored after drain", step45::assert_budget_restored(rt));
}

// ---------------- T1.3 ----------------

static void t13_frontier_modes(HostScheduler& rt) {
    std::printf("-- T1.3 multi-frontier Mode T/L (SlowIdentity churn; trace-based) --\n");
    g_score.report("T1.3a install Slow->Straight->Output program",
                   rt.set_program(slow_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    g_score.report("T1.3b sched_mode := T",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::T) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    // Slow batch: 2 stripes — only the second (row_end > 128) hits the 400 ms
    // slow branch. Fast batches: 8 rows each.
    // D2.10a rotation-aware geometry (issue #64): worker targets are
    // (job_id + per-issue base) with the base advancing +1 per issue, and each
    // worker drains only its own FIFO queue — so the issue right after the slow
    // batch's lands its job_id-0 exactly behind the sleeping stripe at base+1.
    // With ONE sleeping stripe and TWO fast batches, at least one fast batch
    // reaches an idle worker in EVERY issue order, inside the 3-batch budget
    // (TAPID_TEST_WORK_SLABS=9 admits 3 at reserve_peak 3); T1.3d needs only
    // one fast batch to drain to terminal while the slow batch stalls pre-pc1.
    step45::BatchPlan slow_plan{3u, {step45::SeqSpec{1301u, 2u * (uint32_t)ROW_DIM_PER_BLOCK}}};
    step45::BatchPlan fast_plan{4u, {step45::SeqSpec{1302u, 8u}, step45::SeqSpec{1303u, 8u}}};
    step45::submit_plan(rt, slow_plan, kExpertHint);
    step45::submit_plan(rt, fast_plan, kExpertHint);

    bool ok = step45::fetch_and_check_reverse("T1.3", rt, fast_plan, kStraightStages, kFetchTimeout);
    ok = step45::fetch_and_check_reverse("T1.3", rt, slow_plan, kStraightStages, kFetchTimeout) && ok;
    g_score.report("T1.3c values exact under churn (slow + fast batches)", ok);

    const auto tr = step45::read_trace_all(rt);
    g_score.report("T1.3d Mode T auto-adaptive fill: fast batch reaches terminal while slow batch stalls pre-pc1",
                   step45::assert_mode_t_fill(tr, /*slow_batch=*/1301u, /*terminal_pc=*/2u));
    g_score.report("T1.3e Mode T drain: slow batch's advanced frontier not starved",
                   step45::assert_mode_t_no_starvation(tr, 1301u));
    g_score.report("T1.3f budget restored after churn", step45::assert_budget_restored(rt));

    // Mode L: traced single-batch follow — no foreign admission until terminal.
    g_score.report("T1.3g sched_mode := L",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::L) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);
    step45::BatchPlan l_first{5u, {step45::SeqSpec{1304u, 3u * (uint32_t)ROW_DIM_PER_BLOCK}}};
    step45::BatchPlan l_second{6u, {step45::SeqSpec{1305u, 8u}}};
    step45::submit_plan(rt, l_first, kExpertHint);
    step45::submit_plan(rt, l_second, kExpertHint);
    bool l_ok = step45::fetch_and_check_reverse("T1.3L", rt, l_first, kStraightStages, kFetchTimeout);
    l_ok = step45::fetch_and_check_reverse("T1.3L", rt, l_second, kStraightStages, kFetchTimeout) && l_ok;
    g_score.report("T1.3h Mode L values exact", l_ok);
    g_score.report("T1.3i Mode L: traced batch contiguous, no foreign issue until terminal",
                   step45::assert_mode_l_contiguous(step45::read_trace_all(rt), 1304u));

    g_score.report("T1.3j sched_mode := T (restore)",
                   rt.update_config(ConfigField::SchedMode, (uint32_t)SchedMode::T) ==
                       HostCommandResult::Ok);
}

// ---------------- T1.4 ----------------

static void t14_concurrency(HostScheduler& rt) {
    std::printf("-- T1.4 pipeline concurrency + quiesced program swap --\n");
    // Straight program: reserve_peak = 3 per batch; TAPID_TEST_WORK_SLABS=9 admits 3.
    g_score.report("T1.4a install Straight->Output program",
                   rt.set_program(straight_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);

    step45::BatchPlan p{7u, {step45::SeqSpec{1401u, 16u}, step45::SeqSpec{1402u, 16u},
                             step45::SeqSpec{1403u, 16u}, step45::SeqSpec{1404u, 16u},
                             step45::SeqSpec{1405u, 16u}}};
    step45::submit_plan(rt, p, kExpertHint);
    bool ok = step45::fetch_and_check_reverse("T1.4", rt, p, kStraightStages, kFetchTimeout);
    g_score.report("T1.4b five concurrent batches: pairing + computation exact", ok);
    if (!ok) {
        for (const auto& r : step45::read_trace_all(rt)) {
            std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u free=%u->%u\n",
                        r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id, r.node_kind,
                        r.free_before, r.free_after);
        }
        std::printf("    work-pool free now: %u / %u\n",
                    rt.ReadAgentWorkPoolFree(0), (unsigned)N_WORK_SLABS);
        for (uint32_t slab = 0; slab < (uint32_t)N_WORK_SLABS; slab++) {
            const auto d = rt.ReadAgentWorkDebug(0, slab);
            std::printf("    work[%u] st=%u pc=%u req=%llu epoch=%d rows=%u bound=%u\n",
                        slab, (unsigned)d.status, d.pc,
                        (unsigned long long)d.request_id, d.epoch_id,
                        d.token_row_n, d.bound);
        }
    }

    const auto tr = step45::read_trace_all(rt);
    const uint32_t peak = step45::max_concurrent_admissions(tr);
    const uint32_t cap = (uint32_t)N_WORK_SLABS / 3u;
    std::printf("    (admission peak %u, budget cap %u, N_WORK_SLABS %u)\n",
                peak, cap, (unsigned)N_WORK_SLABS);
    g_score.report("T1.4c multi-frontier active (peak >= 2) within the budget cap (peak <= cap)",
                   peak >= 2u && peak <= cap);
    const bool budget_ok = step45::assert_budget_restored(rt);
    g_score.report("T1.4d budget restored", budget_ok);
    if (!budget_ok && ok) {
        std::printf("    work-pool free now: %u / %u\n",
                    rt.ReadAgentWorkPoolFree(0), (unsigned)N_WORK_SLABS);
        for (uint32_t slab = 0; slab < (uint32_t)N_WORK_SLABS; slab++) {
            const auto d = rt.ReadAgentWorkDebug(0, slab);
            std::printf("    work[%u] st=%u pc=%u req=%llu epoch=%d rows=%u bound=%u\n",
                        slab, (unsigned)d.status, d.pc,
                        (unsigned long long)d.request_id, d.epoch_id,
                        d.token_row_n, d.bound);
        }
    }

    // Quiesced program swap: set_program quiesces admission + waits for drain by
    // contract; a batch after the swap must run the NEW program shape.
    g_score.report("T1.4e quiesced swap to Slow program accepted",
                   rt.set_program(slow_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::BatchPlan post{8u, {step45::SeqSpec{1406u, 8u}}};
    step45::submit_plan(rt, post, kExpertHint);
    const bool post_ok = step45::fetch_and_check_reverse("T1.4post", rt, post,
                                                         kStraightStages, kFetchTimeout);
    g_score.report("T1.4f post-swap batch runs the new program (values exact)", post_ok);
    if (!post_ok) {
        for (const auto& r : step45::read_trace_all(rt)) {
            std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u free=%u->%u\n",
                        r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id, r.node_kind,
                        r.free_before, r.free_after);
        }
        std::printf("    work-pool free now: %u / %u\n",
                    rt.ReadAgentWorkPoolFree(0), (unsigned)N_WORK_SLABS);
        for (uint32_t slab = 0; slab < (uint32_t)N_WORK_SLABS; slab++) {
            const auto d = rt.ReadAgentWorkDebug(0, slab);
            std::printf("    work[%u] st=%u pc=%u req=%llu epoch=%d rows=%u bound=%u\n",
                        slab, (unsigned)d.status, d.pc,
                        (unsigned long long)d.request_id, d.epoch_id,
                        d.token_row_n, d.bound);
        }
    }
}

// ---------------- T1.2 ----------------

static void t12_local_dispatch(HostScheduler& rt) {
    std::printf("-- T1.2 local dispatch-combine (BulkByDevice via WriteLocal) --\n");
    g_score.report("T1.2a install LocalDispatch->Regroup->Output->Combine->Output program",
                   rt.set_program(local_dispatch_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);

    step45::BatchPlan p{9u, {step45::SeqSpec{1201u, 1u}, step45::SeqSpec{1202u, 5u},
                             step45::SeqSpec{1203u, 130u}}};
    step45::submit_plan(rt, p, kExpertHint);
    TensorResult got = rt.FetchResult(1203u, std::chrono::milliseconds(30000));

    g_score.report("T1.2b k=2 local dispatch/regroup/combine exact",
                   step45::expect_local_dispatch_combine_rows(
                       "T1.2", got.payload, p, p.seqs.back(), 2u));
    const bool budget_ok = step45::assert_budget_restored(rt);
    g_score.report("T1.2c budget restored", budget_ok);
    if (!budget_ok) {
        for (const auto& r : step45::read_trace_all(rt)) {
            std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u "
                        "src=%u sink=%u free=%u->%u reserve=%u\n",
                        r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id, r.node_kind,
                        r.source_dblock, r.sink_dblock, r.free_before, r.free_after,
                        r.reserve_peak);
        }
        std::printf("    work-pool free now: %u / %u\n",
                    rt.ReadAgentWorkPoolFree(0), (unsigned)N_WORK_SLABS);
        for (uint32_t slab = 0; slab < (uint32_t)N_WORK_SLABS; slab++) {
            const auto d = rt.ReadAgentWorkDebug(0, slab);
            std::printf("    work[%u] st=%u pc=%u req=%llu epoch=%d rows=%u bound=%u\n",
                        slab, (unsigned)d.status, d.pc,
                        (unsigned long long)d.request_id, d.epoch_id,
                        d.token_row_n, d.bound);
        }
    }
}

// ---------------- probe (debug bisect: ./wheel_e2e_test 0 1 2 --probe <rows>) ----------------

static void probe_rows(HostScheduler& rt, uint32_t rows) {
    std::printf("-- probe: single sequence, %u rows --\n", rows);
    g_score.report("probe install straight program",
                   rt.set_program(straight_program(), std::chrono::milliseconds(10000)) ==
                       HostCommandResult::Ok);
    step45::reset_trace_all(rt);
    step45::BatchPlan p{1u, {step45::SeqSpec{9001u, rows}}};
    step45::submit_plan(rt, p, kExpertHint);
    TensorResult got = rt.FetchResult(9001u, std::chrono::milliseconds(20000));
    std::printf("  probe fetch: %s (size=%zu)\n", got.empty() ? "TIMEOUT" : "ok", got.size());
    if (!got.empty()) {
        g_score.report("probe values exact",
                       step45::expect_exact_rows(
                           "probe", got.payload, p, p.seqs[0], kStraightStages));
    }
    const auto tr = step45::read_trace_all(rt);
    std::printf("  trace: %zu records\n", tr.size());
    for (const auto& r : tr) {
        std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u src=%u sink=%u "
                    "srcpool=%u sinkpool=%u free=%u->%u\n",
                    r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id, r.node_kind,
                    r.source_dblock, r.sink_dblock, r.source_pool, r.sink_pool,
                    r.free_before, r.free_after);
    }
    std::printf("  work-pool free: %u / %u\n", rt.ReadAgentWorkPoolFree(0),
                (unsigned)N_WORK_SLABS);
}

// ---------------- corpus-only debug (./wheel_e2e_test 0 1 2 --corpus [n_seqs]) ----------------

static void corpus_only(HostScheduler& rt, uint32_t n_seqs) {
    std::printf("-- corpus debug: first %u seqs of the ragged corpus --\n", n_seqs);
    rt.set_program(straight_program(), std::chrono::milliseconds(10000));
    step45::reset_trace_all(rt);

    const auto plans = step45::ragged_corpus((uint32_t)ROW_DIM_PER_BLOCK, 1100u);
    uint32_t submitted = 0;
    std::vector<std::pair<step45::BatchPlan, step45::SeqSpec>> subs;
    for (const auto& p : plans) {
        for (const auto& s : p.seqs) {
            if (submitted >= n_seqs) break;
            std::vector<float> m = step45::make_seq_matrix(p, s);
            rt.SubmitToken(s.seq_id, m.data(), m.size(), s.n_rows, p.n_cols,
                           kExpertHint);
            subs.push_back({p, s});
            submitted++;
        }
    }
    for (const auto& [p, s] : subs) {
        TensorResult got = rt.FetchResult(s.seq_id, std::chrono::milliseconds(30000));
        std::printf("  seq %llu (%u rows): %s\n", (unsigned long long)s.seq_id, s.n_rows,
                    got.empty() ? "TIMEOUT"
                                : (step45::expect_exact_rows(
                                       "corpus", got.payload, p, s, kStraightStages)
                                       ? "exact" : "WRONG"));
    }
    std::vector<IssueTraceRecord> buf(N_TRACE);
    for (int d = 0; d < (int)MAX_DEVICES; d++) {
        const uint32_t n = rt.ReadAgentTrace(d, buf.data(), N_TRACE);
        std::printf("  device %d: %u trace records, free=%u/%u\n", d, n,
                    rt.ReadAgentWorkPoolFree(d), (unsigned)N_WORK_SLABS);
        for (uint32_t i = 0; i < n; i++) {
            const auto& r = buf[i];
            std::printf("    round=%u ev=%u pc=%u pc_out=%u batch=%u kind=%u free=%u->%u\n",
                        r.round, (unsigned)r.event, r.pc, r.pc_out, r.batch_id, r.node_kind,
                        r.free_before, r.free_after);
        }
    }
}

// ---------------- main ----------------

int main(int argc, char** argv) {
    std::printf("=== Phase 5a Step 4.5 — Tier 1 two-wheel E2E gate ===\n");
    std::printf("    (N_WORK_SLABS=%u%s)\n", (unsigned)N_WORK_SLABS,
#ifdef TAPID_TEST_WORK_SLABS
                " [test knob, issue #37]"
#else
                ""
#endif
    );

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < (int)MAX_DEVICES) {
        std::printf("[SKIP] needs %d CUDA devices (found %d) — run on the GPU node.\n",
                    (int)MAX_DEVICES, ndev);
        return 0;
    }

    int gpu_ids[MAX_DEVICES];
    int gi = 0;
    uint32_t probe = 0, corpus = 0;
    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--probe") == 0 && a + 1 < argc) {
            probe = (uint32_t)std::atoi(argv[++a]);
            continue;
        }
        if (std::strcmp(argv[a], "--corpus") == 0 && a + 1 < argc) {
            corpus = (uint32_t)std::atoi(argv[++a]);
            continue;
        }
        if (gi < (int)MAX_DEVICES) gpu_ids[gi++] = std::atoi(argv[a]);
    }
    // Fill unspecified slots with device ids NOT already chosen. `gpu_ids[gi] = gi` looks
    // equivalent and is, only while the caller passes 0..n-1: `1 2 3` yielded {1,2,3,3}, and
    // a device cannot peer with itself, so cudaDeviceCanAccessPeer(3,3) returned 0 and the
    // P2P probe blocked every case behind it while printing perfectly healthy pairs first.
    for (int next = 0; gi < (int)MAX_DEVICES && next < 4096; next++) {
        bool used = false;
        for (int k = 0; k < gi; k++) used = used || (gpu_ids[k] == next);
        if (!used) gpu_ids[gi++] = next;
    }

    HostScheduler rt;
    if (!rt.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        std::printf("[FAIL] HostScheduler::Initialize\n");
        return 1;
    }
    rt.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    // Tier 1 is single-device by design (DESIGN §2.8): disable hotspot expert
    // migration so queued batches don't get re-routed to other devices mid-test.
    // Cross-device movement is Tier 2/3 scope (movement_e2e_test).
    rt.update_config(ConfigField::HotspotSbThreshold, 0xFFFFFFFFu);

    if (probe != 0) {
        probe_rows(rt, probe);
        rt.Shutdown();
        std::printf("=== probe done: %d passed, %d failed ===\n", g_score.pass, g_score.fail);
        return 0;
    }
    if (corpus != 0) {
        corpus_only(rt, corpus);
        rt.Shutdown();
        return 0;
    }

    t11_straight(rt);
    t13_frontier_modes(rt);
    t14_concurrency(rt);
    t12_local_dispatch(rt);

    rt.Shutdown();
    std::printf("=== wheel e2e gate: %d passed, %d failed, %d blocked ===\n",
                g_score.pass, g_score.fail, g_score.blocked);
    return g_score.fail == 0 ? 0 : 1;
}
