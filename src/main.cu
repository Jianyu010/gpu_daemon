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
        scheduler.StartSelfTest();   // Phase 2.5: feed test data until stopped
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
            // Task 8 formal distinguishable-output verification.
            // Both input data (TEST_INPUT_VALUE = 1.0) and expert weights for
            // expert id 1 (= float(expert_id) = 1.0) are deterministic, so the
            // expected output value at index [0,0] is closed-form:
            //   MatrixSum(input, expert) = 1.0 + 1.0           = 2.0
            //   Gemm(input, expert)      = sum_k 1.0 * 1.0 = K = EXPERT_DIM_0
            // These differ by EXPERT_DIM_0 / 2 ≈ 4096× — far outside any
            // realistic float-noise tolerance, so a single sample is enough.
            const float expected_matsum = 2.0f;
            const float expected_gemm   = static_cast<float>(EXPERT_DIM_0);

            StageDirective stage_a{};
            stage_a.func      = FuncType::MatrixSum;
            stage_a.directive = DirectiveType::Standard2D;
            stage_a.dep       = StageDependency::TileLocal;
            stage_a.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK,
                (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK,
                1u
            };
            // Gemm reuses the same tile-shape params; only the kernel selection
            // changes. dep is irrelevant for a single-stage pipeline (no upstream
            // tiles to depend on); keep TileLocal so the validator path matches.
            StageDirective stage_b = stage_a;
            stage_b.func = FuncType::Gemm;

            // Phase A: enforce MatrixSum pipeline, drain in-flight from the
            // startup default, then sample.
            std::vector<StageDirective> pipe_a{stage_a};
            HostCommandResult ra =
                scheduler.set_pipeline(pipe_a, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            float sample_a = std::numeric_limits<float>::quiet_NaN();
            int   dev_a    = -1;
            bool  got_a    = scheduler.SampleFirstReadyOutput(&sample_a, &dev_a);

            // Phase B: switch to Gemm. Wait long enough for any in-flight
            // MatrixSum tokens to retire and at least one Gemm token to
            // complete on the new pipeline before sampling.
            std::vector<StageDirective> pipe_b{stage_b};
            HostCommandResult rb =
                scheduler.set_pipeline(pipe_b, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(2500));
            float sample_b = std::numeric_limits<float>::quiet_NaN();
            int   dev_b    = -1;
            bool  got_b    = scheduler.SampleFirstReadyOutput(&sample_b, &dev_b);

            // Tolerances: MatrixSum is exact float add (no rounding), Gemm has
            // K-term accumulation rounding so allow 0.5% relative slack.
            const float tol_matsum = 1e-3f;
            const float tol_gemm   = 0.005f * expected_gemm;

            bool matsum_match = got_a && std::fabs(sample_a - expected_matsum) < tol_matsum;
            bool gemm_match   = got_b && std::fabs(sample_b - expected_gemm)   < tol_gemm;
            bool distinguishable =
                got_a && got_b &&
                std::fabs(sample_a - sample_b) > (expected_gemm / 2.0f);

            std::cout << "[Phase3 TwoPipeline] set_pipeline MatrixSum result="
                      << static_cast<uint32_t>(ra)
                      << " sample[gpu" << dev_a << "]=" << sample_a
                      << " expected=" << expected_matsum
                      << " match=" << (matsum_match ? "yes" : "NO") << std::endl;
            std::cout << "[Phase3 TwoPipeline] set_pipeline Gemm      result="
                      << static_cast<uint32_t>(rb)
                      << " sample[gpu" << dev_b << "]=" << sample_b
                      << " expected=" << expected_gemm
                      << " match=" << (gemm_match ? "yes" : "NO") << std::endl;
            std::cout << "[Phase3 TwoPipeline] distinguishable="
                      << (distinguishable ? "yes" : "NO")
                      << " PASS=" << (matsum_match && gemm_match && distinguishable
                                        ? "yes" : "NO")
                      << std::endl;
        }

        if (std::getenv("TAPID_PHASE3_MULTISTAGE") != nullptr) {
            // Phase 3C smoke: stage 0 writes MatrixSum into HBM intermediate
            // storage; stage 1 is promoted through JobWaitingList/PromotionQueue
            // and applies ReLU into the host-visible TokenOutBuffer.
            const float expected = 2.0f;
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
            stage1.func = FuncType::ReLU;

            std::vector<StageDirective> stages{stage0, stage1};
            HostCommandResult result =
                scheduler.set_pipeline(stages, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(2500));

            float sample = std::numeric_limits<float>::quiet_NaN();
            int dev = -1;
            bool got = scheduler.SampleFirstReadyOutput(&sample, &dev);
            bool match = got && std::fabs(sample - expected) < 1e-3f;

            std::cout << "[Phase3 MultiStage] set_pipeline result="
                      << static_cast<uint32_t>(result)
                      << " sample[gpu" << dev << "]=" << sample
                      << " expected=" << expected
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

            StageDirective relu_stage = stage;
            relu_stage.func = FuncType::ReLU;
            std::vector<StageDirective> multi{stage, relu_stage};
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
                // Settle then sample output to confirm pipeline still live.
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                float ms_sample = std::numeric_limits<float>::quiet_NaN();
                bool ms_got = scheduler.SampleFirstReadyOutput(&ms_sample);
                bool ms_pass = (init_r == HostCommandResult::Ok) &&
                               (ms_timeout == 0) && ms_got &&
                               std::isfinite(ms_sample);

                std::cout << "[Phase3 DescStress/MultistageG6]"
                          << " ok=" << ms_ok << "/16"
                          << " timeout=" << ms_timeout
                          << " sample=" << ms_sample
                          << " PASS=" << (ms_pass ? "yes" : "NO")
                          << std::endl;
            }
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
