#include <atomic>
#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <iostream>
#include <thread>

#include "host_main.cuh"
#include "daemons.cuh"
#include "workers.cuh"

void signal_handler(int sig) {
    std::cout << "\nCaught signal " << sig << ", shutting down..." << std::endl;
    exit(0);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    int device_id = 0;
    
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [device_id]" << std::endl;
        return 1;
    }
    
    if (argc == 2) {
        device_id = std::atoi(argv[1]);
        if (device_id < 0) {
            std::cerr << "Error: device_id must be non-negative" << std::endl;
            return 1;
        }
    }
    
    cudaSetDevice(device_id);
    printf("[Host] Device set to %d\n", device_id);
    
    try {
        HostToDeviceCommunicator comm(device_id);
        
        if (!comm.Initialize()) {
            std::cerr << "Failed to initialize" << std::endl;
            return 1;
        }

        printf("[Host] Buffer Status right after initialization:\n");
        comm.CheckInputBufferStatus();
        comm.CheckOutputBufferStatus();
        printf("[Host] Buffer Contents right after initialization:\n");
        comm.PrintInputBuffers();
        comm.PrintOutputBuffers();
        printf("\n[Host] Stop Flag right after initialization %u: \n", comm.IsStopped());
        
        cudaStream_t ws, ds;
        cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking);
        comm.LaunchKernels(ws, ds);
        comm.StartMoveIn();
        comm.StartMoveOut();
        comm.StartBusyWatcher();

        printf("[Host] Buffer Status right after kernel launch:\n");
        comm.CheckInputBufferStatus();
        comm.CheckOutputBufferStatus();
        
        std::cout << "[Host] System running. Press Ctrl+C to stop." << std::endl;
        
        int milliseconds = 0;
        while (comm.IsStopped() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            milliseconds++;
            
            if (milliseconds % 100 == 0) {
                std::cout << "[Host] Status: MoveIn=" << comm.IsMoveInRunning()
                         << ", MoveOut=" << comm.IsMoveOutRunning()
                         << ", BusyWatcher=" << comm.IsBusyWatcherRunning()
                         << ", Time=" << milliseconds << "ms" << std::endl;
                
                comm.CheckInputBufferStatus();
                comm.CheckOutputBufferStatus();
                comm.CheckJobQueueInfo();
                comm.CheckDaemonStatus();
                comm.CheckScoreBoardStatus();
                comm.CheckWorkerStatus();
                comm.CheckBusyWatcherStatus();
                // comm.CheckScoreBoardWatcherStatus();
            }
        }
        printf("\n[Host] Current Stop Flag %u: \n", comm.IsStopped());
        // cudaDeviceSynchronize();
        printf("\n[Host] Final Status after device sync: \n");
        comm.CheckInputBufferStatus();
        comm.CheckOutputBufferStatus();
        comm.CheckJobQueueInfo();
        comm.CheckDaemonStatus();
        comm.CheckScoreBoardStatus();
        comm.CheckWorkerStatus();
        comm.CheckBusyWatcherStatus();
        comm.CheckScoreBoardWatcherStatus();
        printf("\n[Host] Buffer content after device sync:\n");
        comm.PrintInputBuffers();
        comm.PrintOutputBuffers();

        cudaStreamDestroy(ws);
        cudaStreamDestroy(ds);
    } catch (const std::exception& e) {
        std::cerr << "[Host] Error: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "[Host] Shutdown complete" << std::endl;
    return 0;
}
