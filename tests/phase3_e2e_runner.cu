#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "host_scheduler.cuh"

namespace {

constexpr const char* kAllCases[] = {
    "exercise",
    "two-pipeline",
    "multistage",
    "descriptor-stress",
    "rowstripe",
    "crossstripe",
    "fullbarrier",
    "update-twostage",
    "pipeline-switch-drain",
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s <gpu0> ... <gpuN> [--case <name> | --all]\n"
        "Cases: exercise, two-pipeline, multistage, descriptor-stress,\n"
        "       rowstripe, crossstripe, fullbarrier, update-twostage,\n"
        "       pipeline-switch-drain\n"
        "Legacy env vars are also accepted when no --case/--all is provided.\n",
        argv0);
}

StageDirective MatrixSumStage(StageDependency dep = StageDependency::TileLocal) {
    StageDirective stage{};
    stage.func = FuncType::MatrixSum;
    stage.directive = DirectiveType::Standard2D;
    stage.dep = dep;
    stage.params.gemm = {0u, 0u, 0u, 1u};
    return stage;
}

std::vector<float> TestInput() {
    return std::vector<float>(N_TOKEN_BUFFER * EXPERT_DIM_0, TEST_INPUT_VALUE);
}

bool RunExercise(HostScheduler& scheduler) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    StageDirective stage = MatrixSumStage();
    HostCommandResult set_result =
        scheduler.set_pipeline({stage}, std::chrono::milliseconds(2000));
    HostCommandResult update_result =
        scheduler.update_directive(0u, stage, std::chrono::milliseconds(2000));
    std::cout << "[Phase3] set_pipeline result="
              << static_cast<uint32_t>(set_result) << std::endl;
    std::cout << "[Phase3] update_directive result="
              << static_cast<uint32_t>(update_result) << std::endl;
    return set_result == HostCommandResult::Ok && update_result == HostCommandResult::Ok;
}

bool RunTwoPipeline(HostScheduler& scheduler) {
    const float expected_matsum = 2.0f;
    const float expected_elmmul = 1.0f;
    const float tol = 1e-3f;
    std::vector<float> input = TestInput();
    constexpr uint32_t expert_hint = 1u;

    StageDirective sd = MatrixSumStage();
    sd.func = FuncType::MatrixSum;
    HostCommandResult ra = scheduler.set_pipeline({sd}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_a = 0xFFFF'0001ULL;
    scheduler.SubmitToken(id_a, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                          expert_hint);
    auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(15000));
    float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];

    sd.func = FuncType::ElemMul;
    HostCommandResult rb = scheduler.set_pipeline({sd}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const uint64_t id_b = 0xFFFF'0002ULL;
    scheduler.SubmitToken(id_b, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                          expert_hint);
    auto res_b = scheduler.FetchResult(id_b, std::chrono::milliseconds(15000));
    float sample_b = res_b.empty() ? std::numeric_limits<float>::quiet_NaN() : res_b[0];

    bool matsum_ok = !res_a.empty() && std::fabs(sample_a - expected_matsum) < tol;
    bool elmmul_ok = !res_b.empty() && std::fabs(sample_b - expected_elmmul) < tol;
    bool transition = !res_a.empty() && !res_b.empty() && std::fabs(sample_a - sample_b) > tol;

    std::cout << "[Phase3 TwoPipeline] set_pipeline MatrixSum result="
              << static_cast<uint32_t>(ra)
              << " sample=" << sample_a
              << " expected=" << expected_matsum
              << " match=" << (matsum_ok ? "yes" : "NO") << std::endl;
    std::cout << "[Phase3 TwoPipeline] set_pipeline ElemMul   result="
              << static_cast<uint32_t>(rb)
              << " sample=" << sample_b
              << " expected=" << expected_elmmul
              << " match=" << (elmmul_ok ? "yes" : "NO") << std::endl;
    std::cout << "[Phase3 TwoPipeline] transition_observed="
              << (transition ? "yes" : "NO")
              << " PASS=" << (matsum_ok && elmmul_ok && transition ? "yes" : "NO")
              << std::endl;
    return ra == HostCommandResult::Ok && rb == HostCommandResult::Ok &&
           matsum_ok && elmmul_ok && transition;
}

bool RunMultistage(HostScheduler& scheduler) {
    const float expected_stage0 = 2.0f;
    const float expected_final = 2.0f / (1.0f + std::exp(-2.0f));
    const float tol = 1e-3f;

    StageDirective stage0 = MatrixSumStage();
    StageDirective stage1 = stage0;
    stage1.func = FuncType::SiLU;
    HostCommandResult result =
        scheduler.set_pipeline({stage0, stage1}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    std::vector<float> input = TestInput();
    const uint64_t id_ms = 0xFFFF'0010ULL;
    scheduler.SubmitToken(id_ms, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);
    auto res_ms = scheduler.FetchResult(id_ms, std::chrono::milliseconds(20000));
    float sample = res_ms.empty() ? std::numeric_limits<float>::quiet_NaN() : res_ms[0];
    bool match = !res_ms.empty() && std::fabs(sample - expected_final) < tol;

    std::cout << "[Phase3 MultiStage] set_pipeline result="
              << static_cast<uint32_t>(result)
              << " sample=" << sample
              << " expected_stage0=" << expected_stage0
              << " expected_final=" << expected_final
              << " match=" << (match ? "yes" : "NO")
              << " PASS=" << (result == HostCommandResult::Ok && match ? "yes" : "NO")
              << std::endl;
    return result == HostCommandResult::Ok && match;
}

bool RunDescriptorStress(HostScheduler& scheduler) {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    StageDirective stage = MatrixSumStage();

    uint32_t ok_count = 0;
    for (int i = 0; i < 16; i++) {
        HostCommandResult sr =
            scheduler.set_pipeline({stage}, std::chrono::milliseconds(1000));
        HostCommandResult ur =
            scheduler.update_directive(0u, stage, std::chrono::milliseconds(1000));
        if (sr == HostCommandResult::Ok) ok_count++;
        if (ur == HostCommandResult::Ok) ok_count++;
    }

    StageDirective silu_stage = stage;
    silu_stage.func = FuncType::SiLU;
    std::vector<StageDirective> multi{stage, silu_stage};
    HostCommandResult multi_result =
        scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
    bool multi_ok = (multi_result == HostCommandResult::Ok);

    std::cout << "[Phase3 DescStress] ok_count=" << ok_count
              << "/32 multi_stage_accepted="
              << (multi_ok ? "yes" : "no")
              << " (result=" << static_cast<uint32_t>(multi_result) << ")"
              << std::endl;

    HostCommandResult init_r =
        scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    uint32_t ms_ok = 0, ms_timeout = 0;
    for (int i = 0; i < 8; i++) {
        HostCommandResult sr =
            scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
        HostCommandResult ur =
            scheduler.update_directive(0u, stage, std::chrono::milliseconds(1000));
        if (sr == HostCommandResult::Ok) ms_ok++;
        else if (sr == HostCommandResult::Timeout) ms_timeout++;
        if (ur == HostCommandResult::Ok) ms_ok++;
        else if (ur == HostCommandResult::Timeout) ms_timeout++;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const float expected = 2.0f / (1.0f + std::exp(-2.0f));
    std::vector<float> input = TestInput();
    const uint64_t id_stress = 0xFFFF'0020ULL;
    scheduler.SubmitToken(id_stress, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);
    auto res = scheduler.FetchResult(id_stress, std::chrono::milliseconds(5000));
    float sample = res.empty() ? std::numeric_limits<float>::quiet_NaN() : res[0];
    bool pass = init_r == HostCommandResult::Ok && ms_timeout == 0 &&
                !res.empty() && std::fabs(sample - expected) < 1e-3f;

    std::cout << "[Phase3 DescStress/MultistageG6]"
              << " ok=" << ms_ok << "/16"
              << " timeout=" << ms_timeout
              << " sample=" << sample
              << " PASS=" << (pass ? "yes" : "NO")
              << std::endl;
    return ok_count == 32 && multi_ok && pass;
}

bool RunDepSmoke(HostScheduler& scheduler, StageDependency dep, const char* label,
                 uint64_t sentinel_id) {
    const float expected = 2.0f / (1.0f + std::exp(-2.0f));
    const float tol = 1e-3f;
    StageDirective s0 = MatrixSumStage(dep);
    StageDirective s1 = s0;
    s1.func = FuncType::SiLU;
    s1.dep = StageDependency::TileLocal;

    HostCommandResult r = scheduler.set_pipeline({s0, s1}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::vector<float> input = TestInput();
    scheduler.SubmitToken(sentinel_id, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);
    auto res = scheduler.FetchResult(sentinel_id, std::chrono::milliseconds(20000));
    float sample = res.empty() ? std::numeric_limits<float>::quiet_NaN() : res[0];
    bool match = !res.empty() && std::fabs(sample - expected) < tol;

    std::cout << "[Phase3 " << label << "] set_pipeline result="
              << static_cast<uint32_t>(r)
              << " dep=" << static_cast<uint32_t>(dep)
              << " sample=" << sample
              << " expected=" << expected
              << " match=" << (match ? "yes" : "NO")
              << " PASS=" << (r == HostCommandResult::Ok && match ? "yes" : "NO")
              << std::endl;
    return r == HostCommandResult::Ok && match;
}

bool RunUpdateTwoStage(HostScheduler& scheduler) {
    const float expected_a = 2.0f / (1.0f + std::exp(-2.0f));
    const float expected_b = 3.0f;
    const float tol = 1e-3f;
    std::vector<float> input = TestInput();

    StageDirective base = MatrixSumStage();
    StageDirective s0a = base;
    StageDirective s1a = base;
    s1a.func = FuncType::SiLU;
    HostCommandResult ra = scheduler.set_pipeline({s0a, s1a}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_a = 0xFFFF'0040ULL;
    scheduler.SubmitToken(id_a, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);
    auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(20000));
    float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];

    StageDirective s0b = base;
    StageDirective s1b = base;
    HostCommandResult rb = scheduler.set_pipeline({s0b, s1b}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_b = 0xFFFF'0041ULL;
    scheduler.SubmitToken(id_b, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0, 1u);
    auto res_b = scheduler.FetchResult(id_b, std::chrono::milliseconds(20000));
    float sample_b = res_b.empty() ? std::numeric_limits<float>::quiet_NaN() : res_b[0];

    bool match_a = !res_a.empty() && std::fabs(sample_a - expected_a) < tol;
    bool match_b = !res_b.empty() && std::fabs(sample_b - expected_b) < tol;
    bool transition = !res_a.empty() && !res_b.empty() && std::fabs(sample_a - sample_b) > tol;
    bool pass = match_a && match_b && transition &&
                ra == HostCommandResult::Ok && rb == HostCommandResult::Ok;

    std::cout << "[Phase3 UpdateTwoStage] pipelineA result="
              << static_cast<uint32_t>(ra)
              << " sample=" << sample_a
              << " expected=" << expected_a
              << " match=" << (match_a ? "yes" : "NO") << std::endl;
    std::cout << "[Phase3 UpdateTwoStage] pipelineB result="
              << static_cast<uint32_t>(rb)
              << " sample=" << sample_b
              << " expected=" << expected_b
              << " match=" << (match_b ? "yes" : "NO") << std::endl;
    std::cout << "[Phase3 UpdateTwoStage] transition_observed="
              << (transition ? "yes" : "NO")
              << " PASS=" << (pass ? "yes" : "NO") << std::endl;
    return pass;
}

// ---------------------------------------------------------------------------
// P3-SW: pipeline-switch-drain
//
// Verifies Contract-A host admission-barrier semantics:
//   (1) Pre-switch sanity:  P1=MatrixSum → 2.0
//   (2) Post-switch sanity: P2=ElemMul, clean drain (no in-flight) → 1.0
//   (3) HARD GUARANTEE: all tokens submitted AFTER set_pipeline(P2) returns → 1.0
//   (4) PRE-SWITCH TOKENS: tokens queued before the switch produce a known valid
//       value (2.0 or 1.0 depending on whether snapshotted before or after drain).
//       Neither is corruption.
//
// How blocking is verified:
//   Pre-switch tokens are submitted without any sleep before calling set_pipeline.
//   set_pipeline blocks host input admission, waits for accepted but unsnapshotted
//   input to drain out of host/device queues and B_READY/B_FILLING TokenInBuffers,
//   then writes the new descriptor. After set_pipeline returns, ALL subsequently
//   submitted tokens are guaranteed to use P2.
// ---------------------------------------------------------------------------

StageDirective ElemMulStage() {
    StageDirective stage{};
    stage.func = FuncType::ElemMul;
    stage.directive = DirectiveType::Standard2D;
    stage.dep = StageDependency::TileLocal;
    stage.params.gemm = {0u, 0u, 0u, 1u};
    return stage;
}

bool RunPipelineSwitchDrain(HostScheduler& scheduler) {
    const float P1_EXPECTED = 2.0f;  // MatrixSum: input=1.0, expert weights=1.0 → 2.0
    const float P2_EXPECTED = 1.0f;  // ElemMul:   input=1.0, expert weights=1.0 → 1.0
    const float tol = 1e-3f;
    const uint32_t expert_hint = 1u;
    std::vector<float> input = TestInput();

    StageDirective p1 = MatrixSumStage();
    StageDirective p2 = ElemMulStage();

    // -----------------------------------------------------------------------
    // (1) Pre-switch sanity: set P1, submit token, verify P1 output
    // -----------------------------------------------------------------------
    {
        HostCommandResult r =
            scheduler.set_pipeline({p1}, std::chrono::milliseconds(2000));
        if (r != HostCommandResult::Ok) {
            std::cout << "[Phase3 SwitchDrain] FAIL: initial set_pipeline(P1) result="
                      << static_cast<uint32_t>(r) << std::endl;
            return false;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_p1_sanity = 0xFFFF'0200ULL;
    scheduler.SubmitToken(id_p1_sanity, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                          expert_hint);
    auto res_p1_sanity = scheduler.FetchResult(id_p1_sanity, std::chrono::milliseconds(15000));
    float s_p1 = res_p1_sanity.empty() ? std::numeric_limits<float>::quiet_NaN() : res_p1_sanity[0];
    bool p1_sanity_ok = !res_p1_sanity.empty() && std::fabs(s_p1 - P1_EXPECTED) < tol;
    std::cout << "[Phase3 SwitchDrain] (1) P1 sanity: sample=" << s_p1
              << " expected=" << P1_EXPECTED
              << " match=" << (p1_sanity_ok ? "yes" : "NO") << std::endl;
    if (!p1_sanity_ok) return false;

    // -----------------------------------------------------------------------
    // (2) Post-switch sanity: switch to P2 cleanly (no in-flight), verify P2
    // -----------------------------------------------------------------------
    {
        HostCommandResult r =
            scheduler.set_pipeline({p2}, std::chrono::milliseconds(2000));
        if (r != HostCommandResult::Ok) {
            std::cout << "[Phase3 SwitchDrain] FAIL: set_pipeline(P2) clean result="
                      << static_cast<uint32_t>(r) << std::endl;
            return false;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_p2_sanity = 0xFFFF'0201ULL;
    scheduler.SubmitToken(id_p2_sanity, input.data(), input.size(),
                          (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                          expert_hint);
    auto res_p2_sanity = scheduler.FetchResult(id_p2_sanity, std::chrono::milliseconds(15000));
    float s_p2 = res_p2_sanity.empty() ? std::numeric_limits<float>::quiet_NaN() : res_p2_sanity[0];
    bool p2_sanity_ok = !res_p2_sanity.empty() && std::fabs(s_p2 - P2_EXPECTED) < tol;
    std::cout << "[Phase3 SwitchDrain] (2) P2 sanity: sample=" << s_p2
              << " expected=" << P2_EXPECTED
              << " match=" << (p2_sanity_ok ? "yes" : "NO") << std::endl;
    if (!p2_sanity_ok) return false;

    // -----------------------------------------------------------------------
    // (3+4) Main barrier test: switch back to P1, submit N tokens without
    // waiting, then immediately call set_pipeline(P2) while tokens may be
    // accepted-but-unsnapshotted. After switch returns, submit M tokens and
    // verify all M use P2 (hard guarantee).
    // -----------------------------------------------------------------------

    // Reset to P1 for the main test
    {
        HostCommandResult r =
            scheduler.set_pipeline({p1}, std::chrono::milliseconds(2000));
        if (r != HostCommandResult::Ok) {
            std::cout << "[Phase3 SwitchDrain] FAIL: reset to P1 result="
                      << static_cast<uint32_t>(r) << std::endl;
            return false;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Submit N pre-switch tokens WITHOUT waiting — they queue up or start
    constexpr int N_PRE = 4;
    constexpr int M_POST = 4;
    uint64_t pre_ids[N_PRE];
    for (int i = 0; i < N_PRE; i++) {
        pre_ids[i] = 0xFFFF'0210ULL + (uint64_t)i;
        scheduler.SubmitToken(pre_ids[i], input.data(), input.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              expert_hint);
    }

    // Call set_pipeline(P2) — this blocks host admission until accepted but
    // unsnapshotted input has drained, then applies the descriptor update.
    auto t0 = std::chrono::steady_clock::now();
    HostCommandResult switch_result =
        scheduler.set_pipeline({p2}, std::chrono::milliseconds(30000));
    auto t1 = std::chrono::steady_clock::now();
    long elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    bool switch_ok = (switch_result == HostCommandResult::Ok);
    std::cout << "[Phase3 SwitchDrain] (3) switch: result="
              << static_cast<uint32_t>(switch_result)
              << " elapsed_us=" << elapsed_us << std::endl;

    if (!switch_ok) {
        std::cout << "[Phase3 SwitchDrain] FAIL: set_pipeline(P2) during in-flight failed"
                  << std::endl;
        // Still collect pre-switch tokens to avoid dangling requests
        for (int i = 0; i < N_PRE; i++) {
            scheduler.FetchResult(pre_ids[i], std::chrono::milliseconds(15000));
        }
        return false;
    }

    // (3) HARD GUARANTEE: submit M tokens AFTER switch returned → must all be P2
    uint64_t post_ids[M_POST];
    for (int i = 0; i < M_POST; i++) {
        post_ids[i] = 0xFFFF'0220ULL + (uint64_t)i;
        scheduler.SubmitToken(post_ids[i], input.data(), input.size(),
                              (uint32_t)N_TOKEN_BUFFER, (uint32_t)EXPERT_DIM_0,
                              expert_hint);
    }

    int post_ok = 0;
    for (int i = 0; i < M_POST; i++) {
        auto res = scheduler.FetchResult(post_ids[i], std::chrono::milliseconds(15000));
        float v = res.empty() ? std::numeric_limits<float>::quiet_NaN() : res[0];
        bool ok = !res.empty() && std::fabs(v - P2_EXPECTED) < tol;
        if (ok) post_ok++;
        else {
            std::cout << "[Phase3 SwitchDrain] (3) FAIL: post-switch token " << i
                      << " sample=" << v << " expected=" << P2_EXPECTED << std::endl;
        }
    }
    bool post_switch_all_ok = (post_ok == M_POST);
    std::cout << "[Phase3 SwitchDrain] (3) post-switch tokens: "
              << post_ok << "/" << M_POST << " correct (P2=" << P2_EXPECTED << ")" << std::endl;

    // (5) Pre-switch tokens: accept P1 or P2 (not corruption)
    // Tokens queued before switch: snapshotted before drain → P1; after drain → P2.
    int pre_valid = 0;
    int pre_p1 = 0, pre_p2 = 0;
    for (int i = 0; i < N_PRE; i++) {
        auto res = scheduler.FetchResult(pre_ids[i], std::chrono::milliseconds(15000));
        float v = res.empty() ? std::numeric_limits<float>::quiet_NaN() : res[0];
        bool is_p1 = !res.empty() && std::fabs(v - P1_EXPECTED) < tol;
        bool is_p2 = !res.empty() && std::fabs(v - P2_EXPECTED) < tol;
        if (is_p1) { pre_p1++; pre_valid++; }
        else if (is_p2) { pre_p2++; pre_valid++; }
        else {
            std::cout << "[Phase3 SwitchDrain] (5) FAIL: pre-switch token " << i
                      << " sample=" << v << " is neither P1=" << P1_EXPECTED
                      << " nor P2=" << P2_EXPECTED << " (corruption)" << std::endl;
        }
    }
    bool pre_no_corruption = (pre_valid == N_PRE);
    std::cout << "[Phase3 SwitchDrain] (5) pre-switch tokens: "
              << pre_valid << "/" << N_PRE << " valid"
              << " (P1_output=" << pre_p1 << " P2_output=" << pre_p2 << ")" << std::endl;

    bool pass = switch_ok && post_switch_all_ok && pre_no_corruption;
    std::cout << "[Phase3 SwitchDrain] PASS=" << (pass ? "yes" : "NO") << std::endl;
    return pass;
}

bool RunCase(HostScheduler& scheduler, const std::string& name) {
    if (name == "exercise") return RunExercise(scheduler);
    if (name == "two-pipeline") return RunTwoPipeline(scheduler);
    if (name == "multistage") return RunMultistage(scheduler);
    if (name == "descriptor-stress") return RunDescriptorStress(scheduler);
    if (name == "rowstripe") {
        return RunDepSmoke(scheduler, StageDependency::RowStripe, "RowStripe", 0xFFFF'0030ULL);
    }
    if (name == "crossstripe") {
        return RunDepSmoke(scheduler, StageDependency::CrossStripe, "CrossStripe", 0xFFFF'0031ULL);
    }
    if (name == "fullbarrier") {
        return RunDepSmoke(scheduler, StageDependency::FullBarrier, "FullBarrier", 0xFFFF'0032ULL);
    }
    if (name == "update-twostage") return RunUpdateTwoStage(scheduler);
    if (name == "pipeline-switch-drain") return RunPipelineSwitchDrain(scheduler);
    std::cerr << "[phase3-e2e] Unknown case: " << name << std::endl;
    return false;
}

void AddLegacyEnvCases(std::vector<std::string>& cases) {
    if (std::getenv("TAPID_PHASE3_EXERCISE_COMMANDS")) cases.emplace_back("exercise");
    if (std::getenv("TAPID_PHASE3_TWO_PIPELINE")) cases.emplace_back("two-pipeline");
    if (std::getenv("TAPID_PHASE3_MULTISTAGE")) cases.emplace_back("multistage");
    if (std::getenv("TAPID_PHASE3_DESCRIPTOR_STRESS")) cases.emplace_back("descriptor-stress");
    if (std::getenv("TAPID_PHASE3_ROWSTRIPE")) cases.emplace_back("rowstripe");
    if (std::getenv("TAPID_PHASE3_CROSSSTRIPE")) cases.emplace_back("crossstripe");
    if (std::getenv("TAPID_PHASE3_FULLBARRIER")) cases.emplace_back("fullbarrier");
    if (std::getenv("TAPID_PHASE3_UPDATE_TWOSTAGE")) cases.emplace_back("update-twostage");
    if (std::getenv("TAPID_PHASE3_SWITCH_DRAIN"))  cases.emplace_back("pipeline-switch-drain");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < MAX_DEVICES + 2) {
        PrintUsage(argv[0]);
        return 1;
    }

    int gpu_ids[MAX_DEVICES];
    for (int i = 0; i < MAX_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            std::fprintf(stderr, "[phase3-e2e] gpu%d index must be non-negative\n", i);
            return 1;
        }
    }

    std::vector<std::string> cases;
    for (int i = MAX_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") {
            for (const char* c : kAllCases) cases.emplace_back(c);
        } else if (arg == "--case" && i + 1 < argc) {
            cases.emplace_back(argv[++i]);
        } else {
            PrintUsage(argv[0]);
            return 1;
        }
    }
    if (cases.empty()) AddLegacyEnvCases(cases);
    if (cases.empty()) {
        PrintUsage(argv[0]);
        return 1;
    }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
        std::cerr << "[phase3-e2e] Failed to initialize" << std::endl;
        return 1;
    }
    scheduler.LaunchAll();

    bool all_passed = true;
    for (const std::string& c : cases) {
        std::cout << "[phase3-e2e] RUN " << c << std::endl;
        bool passed = RunCase(scheduler, c);
        std::cout << "[phase3-e2e] RESULT " << c << " "
                  << (passed ? "PASS" : "FAIL") << std::endl;
        all_passed = all_passed && passed;
    }

    scheduler.Shutdown();
    return all_passed ? 0 : 1;
}
