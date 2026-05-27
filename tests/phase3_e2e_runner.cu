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
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s <gpu0> <gpu1> <gpu2> [--case <name> | --all]\n"
        "Cases: exercise, two-pipeline, multistage, descriptor-stress,\n"
        "       rowstripe, crossstripe, fullbarrier, update-twostage\n"
        "Legacy env vars are also accepted when no --case/--all is provided.\n",
        argv0);
}

StageDirective MatrixSumStage(StageDependency dep = StageDependency::TileLocal) {
    StageDirective stage{};
    stage.func = FuncType::MatrixSum;
    stage.directive = DirectiveType::Standard2D;
    stage.dep = dep;
    stage.params.gemm = {
        (uint32_t)ROW_DIM_PER_BLOCK,
        (uint32_t)COL_DIM_PER_BLOCK,
        (uint32_t)ROW_DIM_PER_BLOCK,
        1u
    };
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
    scheduler.SubmitToken(id_a, input.data(), input.size(), expert_hint);
    auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(15000));
    float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];

    sd.func = FuncType::ElemMul;
    HostCommandResult rb = scheduler.set_pipeline({sd}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const uint64_t id_b = 0xFFFF'0002ULL;
    scheduler.SubmitToken(id_b, input.data(), input.size(), expert_hint);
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
    scheduler.SubmitToken(id_ms, input.data(), input.size(), 1u);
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
    scheduler.SubmitToken(id_stress, input.data(), input.size(), 1u);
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
    scheduler.SubmitToken(sentinel_id, input.data(), input.size(), 1u);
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
    scheduler.SubmitToken(id_a, input.data(), input.size(), 1u);
    auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(20000));
    float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];

    StageDirective s0b = base;
    StageDirective s1b = base;
    HostCommandResult rb = scheduler.set_pipeline({s0b, s1b}, std::chrono::milliseconds(2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t id_b = 0xFFFF'0041ULL;
    scheduler.SubmitToken(id_b, input.data(), input.size(), 1u);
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
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < N_DEVICES + 2) {
        PrintUsage(argv[0]);
        return 1;
    }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < N_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            std::fprintf(stderr, "[phase3-e2e] gpu%d index must be non-negative\n", i);
            return 1;
        }
    }

    std::vector<std::string> cases;
    for (int i = N_DEVICES + 1; i < argc; i++) {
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
    if (!scheduler.Initialize(gpu_ids)) {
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
