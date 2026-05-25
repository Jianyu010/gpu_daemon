#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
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
            // Task 8 formal exercise: switch between two distinct FuncType
            // pipelines (MatrixSum then Gemm) so the runtime exercises a real
            // FuncType change at the set_pipeline boundary. Output-value diff
            // verification needs controlled input fixtures and is deferred to
            // Phase 3C validation harness (see PROGRESS.md / Task 13).
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            StageDirective stage_a{};
            stage_a.func = FuncType::MatrixSum;
            stage_a.directive = DirectiveType::Standard2D;
            stage_a.dep = StageDependency::TileLocal;
            stage_a.params.gemm = {
                (uint32_t)ROW_DIM_PER_BLOCK,
                (uint32_t)COL_DIM_PER_BLOCK,
                (uint32_t)ROW_DIM_PER_BLOCK,
                1u
            };
            StageDirective stage_b = stage_a;
            stage_b.func = FuncType::Gemm;
            stage_b.dep  = StageDependency::CrossStripe;

            std::vector<StageDirective> pipe_a{stage_a};
            std::vector<StageDirective> pipe_b{stage_b};

            HostCommandResult ra =
                scheduler.set_pipeline(pipe_a, std::chrono::milliseconds(2000));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            HostCommandResult rb =
                scheduler.set_pipeline(pipe_b, std::chrono::milliseconds(2000));
            std::cout << "[Phase3 TwoPipeline] set_pipeline MatrixSum result="
                      << static_cast<uint32_t>(ra)
                      << " Gemm result="
                      << static_cast<uint32_t>(rb) << std::endl;
        }

        if (std::getenv("TAPID_PHASE3_DESCRIPTOR_STRESS") != nullptr) {
            // G6 stress: repeated set_pipeline + update_directive while batches
            // are being issued, plus an invalid-payload (n_stages > 1) check
            // that must be rejected with InvalidPayload after Phase 3C gate.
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

            // Invalid: n_stages > 1 must be rejected by the Phase 3C gate.
            std::vector<StageDirective> multi{stage, stage};
            HostCommandResult reject =
                scheduler.set_pipeline(multi, std::chrono::milliseconds(1000));
            bool reject_ok = (reject == HostCommandResult::InvalidPayload);

            std::cout << "[Phase3 DescStress] ok_count=" << ok_count
                      << "/32 multi_stage_rejected="
                      << (reject_ok ? "yes" : "no")
                      << " (result=" << static_cast<uint32_t>(reject) << ")"
                      << std::endl;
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
