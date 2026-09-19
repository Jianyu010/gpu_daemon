// tapid_test_main.cu — entrypoint of build/tapid_test, the end-to-end self-test app.
//
// Not core runtime: it chooses what to run. It stands up the SyntheticExpertPool,
// installs a one-stage MatrixSum pipeline (out = in + expert matrix; the recipe
// core used to ship as its default PipelineDescriptor), and feeds itself through
// HostScheduler::StartSelfTest, which stays op-agnostic.

#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>

#include "core/host_side/host_scheduler.cuh"
#include "models/workerop/common/op_ids.cuh"   // common_op::MatrixSum — the self-test's pipeline

void signal_handler(int sig) {
    std::cout << "\nCaught signal " << sig << ", shutting down..." << std::endl;
    exit(0);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // Issue #63: 1..MAX_DEVICES physical GPU ids; the count defines the
    // service's active device pool (immutable for its lifetime).
    const int n_devices = argc - 1;
    if (n_devices < 1 || n_devices > (int)MAX_DEVICES) {
        fprintf(stderr, "Usage: %s <gpu0> [gpu1 ...]\n"
                "  Provide 1..%zu physical GPU device index(es); the count sets the"
                " active device pool.\n", argv[0], MAX_DEVICES);
        return 1;
    }

    int gpu_ids[MAX_DEVICES];
    for (int i = 0; i < n_devices; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) {
            fprintf(stderr, "[Host] Error: gpu%d index must be non-negative (got %d)\n", i, gpu_ids[i]);
            return 1;
        }
    }
    printf("[Host] Logical->Physical GPU mapping (%d active):", n_devices);
    for (int i = 0; i < n_devices; i++) printf("  %d->%d", i, gpu_ids[i]);
    printf("\n");

    try {
        HostScheduler scheduler;

        // tapid_test is the end-to-end self-test binary: it stands up the
        // SyntheticExpertPool upstream stand-in and drives it through the real
        // BindExpertPool bridge, then feeds itself via StartSelfTest below.
        // The production daemon (build/tapid) leaves both off.
        if (!scheduler.Initialize(gpu_ids, (uint32_t)n_devices, /*synthetic_experts=*/true)) {
            std::cerr << "[Host] Failed to initialize" << std::endl;
            return 1;
        }

        scheduler.LaunchAll();

        // Core installs nothing by default (the startup PipelineDescriptor is
        // empty and submits are refused until something is installed), so the
        // self-test states its own recipe: one MatrixSum stage over the admitted
        // rectangle. Zero logical extents mean "preserve the admitted active
        // rectangle"; tiling comes from Uniform, not from these parameters.
        StageDirective matrix_sum{};
        matrix_sum.func = common_op::MatrixSum;
        matrix_sum.shape = StageShape::Uniform;
        matrix_sum.dep = StageDependency::TileLocal;
        matrix_sum.params.gemm = {0u, 0u, 0u, 1u};
        const HostCommandResult installed =
            scheduler.set_pipeline({matrix_sum}, std::chrono::milliseconds(10000));
        if (installed != HostCommandResult::Ok) {
            std::cerr << "[Host] set_pipeline(MatrixSum) failed (result="
                      << (uint32_t)installed << ")" << std::endl;
            scheduler.Shutdown();
            return 1;
        }
        if (!scheduler.StartSelfTest()) {
            std::cerr << "[Host] self-test refused to start" << std::endl;
            scheduler.Shutdown();
            return 1;
        }
        std::cout << "[Host] System running. Press Ctrl+C to stop." << std::endl;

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
                scheduler.CheckCoordRequestStatus();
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
