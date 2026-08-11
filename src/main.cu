#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>

#include "host_scheduler.cuh"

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
        scheduler.StartSelfTest();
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
