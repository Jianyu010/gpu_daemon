// Phase 4.5 — tapid service CLI.
//
//   tapid start <gpu0> <gpu1> ... [--socket PATH]   launch service, serve socket
//   tapid ping            [--socket PATH]            PING the running service
//   tapid status          [--socket PATH]            PING + report latency
//   tapid stop                                       SIGTERM the running daemon (via PID file)
//
// `start` runs in the foreground (the surrounding launcher/systemd/nohup decides
// daemonization). It installs SIGINT/SIGTERM handlers for graceful shutdown and
// also stops when a client sends a SHUTDOWN request over the socket.

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include "core/shared/config.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "core/shared/ipc_protocol.h"

namespace {

constexpr const char* kDefaultSocket = "/tmp/tapid.sock";
constexpr const char* kPidFile       = "/tmp/tapid.pid";

std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop.store(true); }

std::string ArgSocket(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--socket") == 0 && i + 1 < argc) return argv[i + 1];
    }
    return kDefaultSocket;
}

// Minimal blocking client used by ping/status. Returns connected fd or -1.
int ConnectSocket(const std::string& path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool WriteAll(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        done += static_cast<size_t>(w);
    }
    return true;
}
bool ReadAll(int fd, void* buf, size_t n) {
    char* p = static_cast<char*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; return false; }
        done += static_cast<size_t>(r);
    }
    return true;
}

int CmdPing(const std::string& path, bool verbose) {
    int fd = ConnectSocket(path);
    if (fd < 0) {
        std::fprintf(stderr, "tapid: cannot connect to %s (is the service running?)\n",
                     path.c_str());
        return 1;
    }
    IpcRequestHeader req{};
    req.magic = IPC_MAGIC;
    req.type = static_cast<uint8_t>(IpcRequestType::Ping);
    req.payload_len = 0;

    auto t0 = std::chrono::steady_clock::now();
    bool ok = WriteAll(fd, &req, sizeof(req));
    IpcResponseHeader resp{};
    ok = ok && ReadAll(fd, &resp, sizeof(resp));
    auto t1 = std::chrono::steady_clock::now();
    ::close(fd);

    if (!ok || resp.magic != IPC_MAGIC ||
        resp.status != static_cast<uint8_t>(IpcStatus::Pong)) {
        std::fprintf(stderr, "tapid: bad PING response\n");
        return 1;
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (verbose) std::printf("tapid: PONG from %s  rtt=%.3f ms\n", path.c_str(), ms);
    else         std::printf("PONG %.3f ms\n", ms);
    return 0;
}

int CmdStop() {
    std::ifstream f(kPidFile);
    if (!f) {
        std::fprintf(stderr, "tapid: no PID file at %s\n", kPidFile);
        return 1;
    }
    pid_t pid = 0;
    f >> pid;
    if (pid <= 0) {
        std::fprintf(stderr, "tapid: invalid PID in %s\n", kPidFile);
        return 1;
    }
    if (::kill(pid, SIGTERM) != 0) {
        std::fprintf(stderr, "tapid: kill(%d) failed: %s\n", pid, std::strerror(errno));
        return 1;
    }
    std::printf("tapid: sent SIGTERM to pid %d\n", pid);
    return 0;
}

int CmdStart(int argc, char** argv) {
    // Issue #63: parse 1..MAX_DEVICES gpu indices (positional, before any --flag).
    // Their count defines the service's active device pool.
    int gpu_ids[MAX_DEVICES];
    int parsed = 0;
    bool excess = false;
    for (int i = 2; i < argc; i++) {
        if (argv[i][0] == '-') break;
        if (parsed >= (int)MAX_DEVICES) { excess = true; break; }
        gpu_ids[parsed++] = std::atoi(argv[i]);
    }
    if (parsed < 1 || excess) {
        std::fprintf(stderr, "Usage: %s start <gpu0> [gpu1 ...] [--socket PATH]\n"
                     "  Provide 1..%zu physical GPU device index(es); the count sets"
                     " the active device pool.\n", argv[0], MAX_DEVICES);
        return 1;
    }
    std::string socket_path = ArgSocket(argc, argv);

    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    HostScheduler scheduler;
    // Production boot: no synthetic weights, no synthetic input. The daemon
    // comes up armed with an UNBOUND weight pool and waits for its owner
    // (vLLM, a user PyTorch script, an HF loader) to call BindExpertPool.
    if (!scheduler.Initialize(gpu_ids, (uint32_t)parsed, /*synthetic_experts=*/false)) {
        std::fprintf(stderr, "tapid: failed to initialize scheduler\n");
        return 1;
    }
    scheduler.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let kernels start

    if (!scheduler.StartIpcServer(socket_path)) {
        std::fprintf(stderr, "tapid: failed to start IPC server on %s\n", socket_path.c_str());
        scheduler.Shutdown();
        return 1;
    }

    { std::ofstream(kPidFile) << ::getpid() << "\n"; }
    std::printf("tapid: service running (pid %d), socket %s. SIGTERM or `tapid stop` to quit.\n",
                ::getpid(), socket_path.c_str());

    while (!g_stop.load() &&
           !scheduler.IpcShutdownRequested() &&
           !scheduler.IsAllStopped()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::printf("tapid: shutting down...\n");
    scheduler.Shutdown();
    ::unlink(kPidFile);
    std::printf("tapid: shutdown complete\n");
    return 0;
}

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage:\n"
        "  %s start <gpu0> ... <gpuN> [--socket PATH]   launch service\n"
        "  %s ping   [--socket PATH]                    ping running service\n"
        "  %s status [--socket PATH]                    ping + latency\n"
        "  %s stop                                      stop running service (PID file)\n",
        argv0, argv0, argv0, argv0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { PrintUsage(argv[0]); return 1; }
    std::string cmd = argv[1];
    if (cmd == "start")  return CmdStart(argc, argv);
    if (cmd == "ping")   return CmdPing(ArgSocket(argc, argv), /*verbose=*/false);
    if (cmd == "status") return CmdPing(ArgSocket(argc, argv), /*verbose=*/true);
    if (cmd == "stop")   return CmdStop();
    PrintUsage(argv[0]);
    return 1;
}
