#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#include "host_scheduler.cuh"

void signal_handler(int sig) {
    std::cout << "\nCaught signal " << sig << ", shutting down..." << std::endl;
    exit(0);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (argc != N_DEVICES + 1) {
        fprintf(stderr, "Usage: %s", argv[0]);
        for (int i = 0; i < N_DEVICES; i++) fprintf(stderr, " <gpu%d>", i);
        fprintf(stderr, "\n  Provide exactly %zu physical GPU device index(es).\n", N_DEVICES);
        return 1;
    }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < N_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            fprintf(stderr, "[Host] Error: gpu%d index must be non-negative (got %d)\n", i, gpu_ids[i]);
            return 1;
        }
    }
    printf("[Host] Logical->Physical GPU mapping:");
    for (int i = 0; i < N_DEVICES; i++) printf("  %d->%d", i, gpu_ids[i]);
    printf("\n");

    try {
        HostScheduler scheduler;

        if (!scheduler.Initialize(gpu_ids)) {
            std::cerr << "[Host] Failed to initialize" << std::endl;
            return 1;
        }

        scheduler.LaunchAll();

        // Self-test conflicts with Phase 3 sentinel tests: both compete for the same
        // token queue and GPU pipeline, causing FetchResult timeouts. Skip self-test
        // when any Phase 3 env var is active so sentinel tokens get immediate access.
        bool phase3_test_active =
            std::getenv("TAPID_PHASE3_EXERCISE_COMMANDS")  != nullptr ||
            std::getenv("TAPID_PHASE3_TWO_PIPELINE")       != nullptr ||
            std::getenv("TAPID_PHASE3_MULTISTAGE")         != nullptr ||
            std::getenv("TAPID_PHASE3_DESCRIPTOR_STRESS")  != nullptr ||
            std::getenv("TAPID_PHASE3_ROWSTRIPE")          != nullptr ||
            std::getenv("TAPID_PHASE3_CROSSSTRIPE")        != nullptr ||
            std::getenv("TAPID_PHASE3_FULLBARRIER")        != nullptr ||
            std::getenv("TAPID_PHASE3_UPDATE_TWOSTAGE")    != nullptr;
        if (!phase3_test_active) {
            scheduler.StartSelfTest();   // Phase 2.5: feed test data until stopped
        }
        std::cout << "[Host] System running. Press Ctrl+C to stop." << std::endl;

        if (std::getenv("TAPID_PHASE3_EXERCISE_COMMANDS") != nullptr) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            StageDirective stage{};
            stage.func = FuncType::MatrixSum;
            stage.directive = DirectiveType::Standard2D;
            stage.dep = StageDependency::TileLocal;
            stage.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK,
                (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK,
                1u
            };
            std::vector<StageDirective> stages{stage};
            HostCommandResult set_result =
                scheduler.set_pipeline(stages, std::chrono::milliseconds(2000));
            HostCommandResult update_result =
                scheduler.update_directive(0u, stage, std::chrono::milliseconds(2000));
            std::cout << "[Phase3] set_pipeline result="
                      << static_cast<uint32_t>(set_result) << std::endl;
            std::cout << "[Phase3] update_directive result="
                      << static_cast<uint32_t>(update_result) << std::endl;
        }

        if (std::getenv("TAPID_PHASE3_TWO_PIPELINE") != nullptr) {
            // Stage-swap distinguishable-output test using the Phase 2.5 I/O interface.
            //
            // Inputs and expert weights are deterministic (all 1.0f), so expected
            // outputs are closed-form:
            //   MatrixSum(input, expert) = 1.0 + 1.0 = 2.0
            //   ElemMul(input, expert)   = 1.0 * 1.0 = 1.0
            //
            // Each phase submits a sentinel token via SubmitToken and retrieves its
            // result via FetchResult — no racy polling against a shared ring buffer.
            const float expected_matsum = 2.0f;
            const float expected_elmmul = 1.0f;
            const float tol             = 1e-3f;

            const size_t n_elem = N_TOKEN_BUFFER * EXPERT_DIM_0;
            std::vector<float> test_input(n_elem, TEST_INPUT_VALUE);
            constexpr uint32_t expert_hint = 1u;

            StageDirective sd{};
            sd.directive = DirectiveType::Standard2D;
            sd.dep       = StageDependency::TileLocal;
            sd.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK, (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK, 1u
            };

            // Phase A — MatrixSum: set pipeline, wait for stabilisation,
            // submit one sentinel token, fetch its result.
            sd.func = FuncType::MatrixSum;
            HostCommandResult ra = scheduler.set_pipeline({sd}, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const uint64_t id_a = 0xFFFF'0001ULL;
            scheduler.SubmitToken(id_a, test_input.data(), n_elem, expert_hint);
            auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(15000));
            float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];
            bool  got_a    = !res_a.empty();

            // Phase B — ElemMul: switch pipeline, drain in-flight MatrixSum tokens,
            // submit a fresh sentinel, fetch its result.
            sd.func = FuncType::ElemMul;
            HostCommandResult rb = scheduler.set_pipeline({sd}, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const uint64_t id_b = 0xFFFF'0002ULL;
            scheduler.SubmitToken(id_b, test_input.data(), n_elem, expert_hint);
            auto res_b = scheduler.FetchResult(id_b, std::chrono::milliseconds(15000));
            float sample_b = res_b.empty() ? std::numeric_limits<float>::quiet_NaN() : res_b[0];
            bool  got_b    = !res_b.empty();

            bool matsum_ok = got_a && std::fabs(sample_a - expected_matsum) < tol;
            bool elmmul_ok = got_b && std::fabs(sample_b - expected_elmmul) < tol;
            bool transition = got_a && got_b && std::fabs(sample_a - sample_b) > tol;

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
        }

        if (std::getenv("TAPID_PHASE3_MULTISTAGE") != nullptr) {
            // Phase 3C smoke: stage 0 MatrixSum (input=1+expert=1 → 2.0f intermediate),
            // stage 1 SiLU (SiLU(2.0) ≈ 1.7616f) — distinct from stage-0 value.
            // SiLU(x) = x / (1 + exp(-x)); SiLU(2.0) ≈ 1.76159f.
            const float expected_stage0 = 2.0f;
            const float expected_final  = 2.0f / (1.0f + std::exp(-2.0f)); // ≈1.7616f
            const float tol = 1e-3f;

            StageDirective stage0{};
            stage0.func = FuncType::MatrixSum;
            stage0.directive = DirectiveType::Standard2D;
            stage0.dep = StageDependency::TileLocal;
            stage0.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK,
                (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK,
                1u
            };
            StageDirective stage1 = stage0;
            stage1.func = FuncType::SiLU;

            std::vector<StageDirective> stages{stage0, stage1};
            HostCommandResult result =
                scheduler.set_pipeline(stages, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(300));

            const size_t n_elem = N_TOKEN_BUFFER * EXPERT_DIM_0;
            std::vector<float> test_input(n_elem, TEST_INPUT_VALUE);
            const uint64_t id_ms = 0xFFFF'0010ULL;
            scheduler.SubmitToken(id_ms, test_input.data(), n_elem, 1u);
            auto res_ms = scheduler.FetchResult(id_ms, std::chrono::milliseconds(20000));
            float sample = res_ms.empty() ? std::numeric_limits<float>::quiet_NaN() : res_ms[0];
            bool  got    = !res_ms.empty();
            bool  match  = got && std::fabs(sample - expected_final) < tol;

            std::cout << "[Phase3 MultiStage] set_pipeline result="
                      << static_cast<uint32_t>(result)
                      << " sample=" << sample
                      << " expected_stage0=" << expected_stage0
                      << " expected_final=" << expected_final
                      << " match=" << (match ? "yes" : "NO")
                      << " PASS=" << (result == HostCommandResult::Ok && match ? "yes" : "NO")
                      << std::endl;
        }

        if (std::getenv("TAPID_PHASE3_DESCRIPTOR_STRESS") != nullptr) {
            // G6 stress phase 1: single-stage descriptor churn while daemon runs.
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            StageDirective stage{};
            stage.func = FuncType::MatrixSum;
            stage.directive = DirectiveType::Standard2D;
            stage.dep = StageDependency::TileLocal;
            stage.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK,
                (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK,
                1u
            };
            std::vector<StageDirective> stages{stage};

            uint32_t ok_count = 0;
            for (int i = 0; i < 16; i++) {
                HostCommandResult sr =
                    scheduler.set_pipeline(stages, std::chrono::milliseconds(1000));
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

            // G6 stress phase 2: descriptor mutations while multi-stage batches
            // actively flow through JobWaitingList -> PromotionQueue -> workers.
            // Install two-stage pipeline, let batches reach steady-state, then
            // fire rapid set_pipeline + update_directive and verify no timeouts.
            {
                HostCommandResult init_r =
                    scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
                // Let several two-stage batches start flowing before mutating.
                std::this_thread::sleep_for(std::chrono::milliseconds(300));

                uint32_t ms_ok = 0, ms_timeout = 0;
                for (int i = 0; i < 8; i++) {
                    HostCommandResult sr =
                        scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
                    HostCommandResult ur =
                        scheduler.update_directive(0u, stage, std::chrono::milliseconds(1000));
                    if (sr == HostCommandResult::Ok)      ms_ok++;
                    else if (sr == HostCommandResult::Timeout) ms_timeout++;
                    if (ur == HostCommandResult::Ok)      ms_ok++;
                    else if (ur == HostCommandResult::Timeout) ms_timeout++;
                }
                // Settle then fetch a sentinel to confirm pipeline still live.
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                const float ms_expected = 2.0f / (1.0f + std::exp(-2.0f));
                const size_t ms_n_elem = N_TOKEN_BUFFER * EXPERT_DIM_0;
                std::vector<float> ms_input(ms_n_elem, TEST_INPUT_VALUE);
                const uint64_t id_stress = 0xFFFF'0020ULL;
                scheduler.SubmitToken(id_stress, ms_input.data(), ms_n_elem, 1u);
                auto ms_res = scheduler.FetchResult(id_stress, std::chrono::milliseconds(5000));
                float ms_sample = ms_res.empty() ? std::numeric_limits<float>::quiet_NaN() : ms_res[0];
                bool ms_got = !ms_res.empty();
                bool ms_pass = (init_r == HostCommandResult::Ok) &&
                               (ms_timeout == 0) && ms_got &&
                               std::fabs(ms_sample - ms_expected) < 1e-3f;

                std::cout << "[Phase3 DescStress/MultistageG6]"
                          << " ok=" << ms_ok << "/16"
                          << " timeout=" << ms_timeout
                          << " sample=" << ms_sample
                          << " PASS=" << (ms_pass ? "yes" : "NO")
                          << std::endl;
            }
        }

        // Helper: build a two-stage MatrixSum->SiLU pipeline with a given dep on stage 0.
        // Expected output: SiLU(2.0) = 2.0/(1+exp(-2.0)) ≈ 1.76159.
        auto run_dep_smoke = [&](StageDependency dep, const char* label,
                                 uint64_t sentinel_id) -> bool {
            const float expected = 2.0f / (1.0f + std::exp(-2.0f));
            const float tol      = 1e-3f;
            StageDirective s0{};
            s0.func      = FuncType::MatrixSum;
            s0.directive = DirectiveType::Standard2D;
            s0.dep       = dep;
            s0.params.gemm = {(uint32_t)ROW_DIM_PER_BLOCK, (uint32_t)COL_DIM_PER_BLOCK,
                              (uint32_t)ROW_DIM_PER_BLOCK, 1u};
            StageDirective s1 = s0;
            s1.func = FuncType::SiLU;
            s1.dep  = StageDependency::TileLocal;  // stage 1 has no downstream stage
            std::vector<StageDirective> stages{s0, s1};
            HostCommandResult r = scheduler.set_pipeline(stages, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const size_t n = N_TOKEN_BUFFER * EXPERT_DIM_0;
            std::vector<float> input(n, TEST_INPUT_VALUE);
            scheduler.SubmitToken(sentinel_id, input.data(), n, 1u);
            auto res = scheduler.FetchResult(sentinel_id, std::chrono::milliseconds(20000));
            float sample = res.empty() ? std::numeric_limits<float>::quiet_NaN() : res[0];
            bool  match  = !res.empty() && std::fabs(sample - expected) < tol;
            std::cout << "[Phase3 " << label << "] set_pipeline result="
                      << static_cast<uint32_t>(r)
                      << " dep=" << static_cast<uint32_t>(dep)
                      << " sample=" << sample
                      << " expected≈" << expected
                      << " match=" << (match ? "yes" : "NO")
                      << " PASS=" << (r == HostCommandResult::Ok && match ? "yes" : "NO")
                      << std::endl;
            return r == HostCommandResult::Ok && match;
        };

        if (std::getenv("TAPID_PHASE3_ROWSTRIPE") != nullptr) {
            run_dep_smoke(StageDependency::RowStripe, "RowStripe", 0xFFFF'0030ULL);
        }

        if (std::getenv("TAPID_PHASE3_CROSSSTRIPE") != nullptr) {
            run_dep_smoke(StageDependency::CrossStripe, "CrossStripe", 0xFFFF'0031ULL);
        }

        if (std::getenv("TAPID_PHASE3_FULLBARRIER") != nullptr) {
            run_dep_smoke(StageDependency::FullBarrier, "FullBarrier", 0xFFFF'0032ULL);
        }

        if (std::getenv("TAPID_PHASE3_UPDATE_TWOSTAGE") != nullptr) {
            // Two-stage-to-two-stage descriptor update boundary test.
            //
            // Pipeline A: MatrixSum (TileLocal) -> SiLU (TileLocal)
            //   stage 0 output = 1.0 + 1.0 = 2.0
            //   final  output  = SiLU(2.0) ≈ 1.76159
            //
            // Pipeline B: MatrixSum (TileLocal) -> MatrixSum (TileLocal)
            //   stage 0 output = 1.0 + 1.0 = 2.0
            //   final  output  = 2.0 + expert(1.0) = 3.0
            //
            // Both stages of B use expert weights (all 1.0); stage-1 input is ibuf[0].
            const float expected_a = 2.0f / (1.0f + std::exp(-2.0f)); // ≈ 1.76159
            const float expected_b = 3.0f;
            const float tol = 1e-3f;
            const size_t n = N_TOKEN_BUFFER * EXPERT_DIM_0;
            std::vector<float> input(n, TEST_INPUT_VALUE);

            StageDirective base{};
            base.directive = DirectiveType::Standard2D;
            base.dep       = StageDependency::TileLocal;
            base.params.gemm = {(uint32_t)ROW_DIM_PER_BLOCK, (uint32_t)COL_DIM_PER_BLOCK,
                                (uint32_t)ROW_DIM_PER_BLOCK, 1u};

            // Pipeline A
            StageDirective s0a = base; s0a.func = FuncType::MatrixSum;
            StageDirective s1a = base; s1a.func = FuncType::SiLU;
            HostCommandResult ra = scheduler.set_pipeline({s0a, s1a}, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const uint64_t id_a = 0xFFFF'0040ULL;
            scheduler.SubmitToken(id_a, input.data(), n, 1u);
            auto res_a = scheduler.FetchResult(id_a, std::chrono::milliseconds(20000));
            float sample_a = res_a.empty() ? std::numeric_limits<float>::quiet_NaN() : res_a[0];
            bool  got_a    = !res_a.empty();

            // Pipeline B (update in-place while daemon runs)
            StageDirective s0b = base; s0b.func = FuncType::MatrixSum;
            StageDirective s1b = base; s1b.func = FuncType::MatrixSum;
            HostCommandResult rb = scheduler.set_pipeline({s0b, s1b}, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const uint64_t id_b = 0xFFFF'0041ULL;
            scheduler.SubmitToken(id_b, input.data(), n, 1u);
            auto res_b = scheduler.FetchResult(id_b, std::chrono::milliseconds(20000));
            float sample_b = res_b.empty() ? std::numeric_limits<float>::quiet_NaN() : res_b[0];
            bool  got_b    = !res_b.empty();

            bool match_a    = got_a && std::fabs(sample_a - expected_a) < tol;
            bool match_b    = got_b && std::fabs(sample_b - expected_b) < tol;
            bool transition = got_a && got_b && std::fabs(sample_a - sample_b) > tol;
            bool pass       = match_a && match_b && transition
                              && ra == HostCommandResult::Ok
                              && rb == HostCommandResult::Ok;

            std::cout << "[Phase3 UpdateTwoStage] pipelineA result="
                      << static_cast<uint32_t>(ra)
                      << " sample=" << sample_a
                      << " expected≈" << expected_a
                      << " match=" << (match_a ? "yes" : "NO") << std::endl;
            std::cout << "[Phase3 UpdateTwoStage] pipelineB result="
                      << static_cast<uint32_t>(rb)
                      << " sample=" << sample_b
                      << " expected=" << expected_b
                      << " match=" << (match_b ? "yes" : "NO") << std::endl;
            std::cout << "[Phase3 UpdateTwoStage] transition_observed="
                      << (transition ? "yes" : "NO")
                      << " PASS=" << (pass ? "yes" : "NO") << std::endl;
        }

        int milliseconds = 0;
        while (!scheduler.IsAllStopped()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            milliseconds++;

            if (milliseconds % 100 == 0) {
                std::cout << "[Host] Time=" << milliseconds << "ms" << std::endl;
                scheduler.CheckInputBufferStatus();
                scheduler.CheckOutputBufferStatus();
                scheduler.CheckTokenQueueStatus();
                scheduler.CheckRouterMapStatus();
                scheduler.CheckHelpCoordStatus();
            }
        }

        printf("\n[Host] Final Status after device sync:\n");
        scheduler.PrintFinalStatus();
        scheduler.Shutdown();
    } catch (const std::exception& e) {
        std::cerr << "[Host] Error: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "[Host] Shutdown complete" << std::endl;
    return 0;
}
