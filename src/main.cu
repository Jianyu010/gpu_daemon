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
