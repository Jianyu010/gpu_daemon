#ifndef IPC_SERVER_CUH
#define IPC_SERVER_CUH

// Phase 4.5 — IpcServer: host-side Unix Domain Socket server for tapid.
//
// Pure host-side adapter. Owns an accept loop thread; each accepted connection
// is handled on its own detached thread. Dispatches framed requests to existing
// HostScheduler public methods (SubmitToken / FetchResult / set_pipeline /
// update_directive / update_config). No GPU code, no DeviceAgent access.

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "core/shared/buffer_types.cuh"  // HostCommandResult

class HostScheduler;

class IpcServer {
public:
    IpcServer(HostScheduler* sched, std::string socket_path);
    ~IpcServer();

    // Creates, binds, listens on the Unix socket and spawns the accept thread.
    // Returns false on socket setup failure.
    bool Start();

    // Signals the accept loop to stop, closes the listening fd, unlinks the
    // socket file, and joins the accept thread. Idempotent.
    void Stop();

    // Set true when a client sends a SHUTDOWN request. The daemon main loop
    // polls this to begin graceful shutdown.
    bool ShutdownRequested() const { return shutdown_requested_.load(); }

    const std::string& path() const { return socket_path_; }

private:
    void AcceptLoop();
    void HandleClient(int client_fd);

    // Frame codec. Return false on EOF / fatal error.
    bool ReadFrame(int fd, uint8_t& type, std::vector<uint8_t>& payload);
    bool WriteFrame(int fd, uint8_t status, const void* data, size_t len);
    bool WriteError(int fd, const char* msg);
    void WriteResult(int fd, HostCommandResult r);  // maps result enum -> frame

    HostScheduler*    sched_;
    std::string       socket_path_;
    int               server_fd_{-1};
    std::atomic<bool> running_{false};
    std::atomic<bool> shutdown_requested_{false};
    std::thread       accept_thread_;
};

#endif  // IPC_SERVER_CUH
