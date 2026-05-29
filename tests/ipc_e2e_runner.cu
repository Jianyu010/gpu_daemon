// Phase 4.5 IPC E2E runner — exercises the Unix Domain Socket path on Node_H200.
//
// Usage: ./ipc_e2e_runner <gpu0> ... <gpuN> [--case <name> | --all]
// Cases: ping, submit-fetch, update-config, set-pipeline
//
// Starts a real HostScheduler + IpcServer in-process on a temp socket, then opens
// a raw AF_UNIX client socket and drives requests through the wire protocol —
// the same bytes a Python DaemonClient would send.

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "config.cuh"
#include "host_scheduler.cuh"
#include "ipc_protocol.h"

namespace {

constexpr const char* kSocketPath = "/tmp/tapid_ipc_e2e.sock";

constexpr const char* kAllCases[] = {
    "ping", "submit-fetch", "update-config", "set-pipeline",
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s <gpu0> ... <gpuN> [--case <name> | --all]\n"
        "Cases: ping, submit-fetch, update-config, set-pipeline\n",
        argv0);
}

// ---- raw socket client helpers ----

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

int ConnectClient(const std::string& path) {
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

// Send a framed request. payload may be null when len==0.
bool SendReq(int fd, IpcRequestType type, const void* payload, size_t len) {
    IpcRequestHeader hdr{};
    hdr.magic = IPC_MAGIC;
    hdr.type = static_cast<uint8_t>(type);
    hdr.payload_len = static_cast<uint32_t>(len);
    if (!WriteAll(fd, &hdr, sizeof(hdr))) return false;
    if (len == 0) return true;
    return WriteAll(fd, payload, len);
}

// Read a framed response into (status, payload). Returns false on I/O error.
bool RecvResp(int fd, uint8_t& status, std::vector<uint8_t>& payload) {
    IpcResponseHeader hdr{};
    if (!ReadAll(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != IPC_MAGIC) return false;
    status = hdr.status;
    payload.resize(hdr.payload_len);
    if (hdr.payload_len == 0) return true;
    return ReadAll(fd, payload.data(), hdr.payload_len);
}

// ---- cases ----

bool CasePing(int fd) {
    auto t0 = std::chrono::steady_clock::now();
    if (!SendReq(fd, IpcRequestType::Ping, nullptr, 0)) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    auto t1 = std::chrono::steady_clock::now();
    bool ok = status == static_cast<uint8_t>(IpcStatus::Pong);
    std::printf("[ipc ping] status=%u rtt=%.3f ms %s\n", status,
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                ok ? "PASS" : "FAIL");
    return ok;
}

bool CaseSubmitFetch(int fd) {
    // Match the phase4 hotspot shape so the GPU pipeline produces a result.
    const uint32_t n = static_cast<uint32_t>(EXPERT_DIM_0 * EXPERT_DIM_0);
    const uint64_t req_id = 0x4950'0001ULL;  // "IP..1"
    std::vector<float> data(n, TEST_INPUT_VALUE);

    std::vector<uint8_t> buf(sizeof(IpcSubmitTokenPayload) + (size_t)n * sizeof(float));
    auto* p = reinterpret_cast<IpcSubmitTokenPayload*>(buf.data());
    p->request_id = req_id;
    p->expert_hint = 1u;
    p->n_floats = n;
    std::memcpy(buf.data() + sizeof(IpcSubmitTokenPayload), data.data(),
                (size_t)n * sizeof(float));

    std::printf("[ipc submit] sending %u floats (expert 1)...\n", n);
    if (!SendReq(fd, IpcRequestType::SubmitToken, buf.data(), buf.size())) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    if (status != static_cast<uint8_t>(IpcStatus::Ok)) {
        std::printf("[ipc submit] ack status=%u FAIL\n", status);
        return false;
    }
    std::printf("[ipc submit] ack OK\n");

    IpcFetchResultRequest fr{req_id, 15000u};
    std::printf("[ipc fetch] waiting for result (timeout 15s)...\n");
    if (!SendReq(fd, IpcRequestType::FetchResult, &fr, sizeof(fr))) return false;
    if (!RecvResp(fd, status, payload)) return false;
    if (status != static_cast<uint8_t>(IpcStatus::Ok)) {
        std::printf("[ipc fetch] status=%u FAIL (timeout/empty)\n", status);
        return false;
    }
    if (payload.size() < sizeof(IpcFetchResultResponse)) {
        std::printf("[ipc fetch] short payload FAIL\n");
        return false;
    }
    auto* rh = reinterpret_cast<IpcFetchResultResponse*>(payload.data());
    const float* result = reinterpret_cast<const float*>(
        payload.data() + sizeof(IpcFetchResultResponse));
    size_t got = payload.size() - sizeof(IpcFetchResultResponse);
    bool size_ok = (got == (size_t)rh->n_floats * sizeof(float)) && rh->n_floats > 0;
    bool id_ok = (rh->request_id == req_id);
    std::printf("[ipc fetch] request_id=%llu n_floats=%u first=%.3f %s\n",
                (unsigned long long)rh->request_id, rh->n_floats,
                rh->n_floats ? result[0] : 0.0f,
                (size_ok && id_ok) ? "PASS" : "FAIL");
    return size_ok && id_ok;
}

bool CaseUpdateConfig(int fd) {
    // Valid update -> Ok; restore -> Ok; zero value -> Error(InvalidPayload).
    UpdateConfigPayload up{};
    up.field = ConfigField::NanosleepPollDelayNs;
    up.value = 128u;
    if (!SendReq(fd, IpcRequestType::UpdateConfig, &up, sizeof(up))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok1 = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc update-config] set=128 status=%u %s\n", status, ok1 ? "PASS" : "FAIL");

    up.value = NANOSLEEP_POLL_DELAY_NS;
    if (!SendReq(fd, IpcRequestType::UpdateConfig, &up, sizeof(up))) return false;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok2 = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc update-config] restore status=%u %s\n", status, ok2 ? "PASS" : "FAIL");

    up.value = 0u;  // invalid
    if (!SendReq(fd, IpcRequestType::UpdateConfig, &up, sizeof(up))) return false;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok3 = status == static_cast<uint8_t>(IpcStatus::Error);
    std::printf("[ipc update-config] zero->status=%u (%s) %s\n", status,
                payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                ok3 ? "PASS" : "FAIL");
    return ok1 && ok2 && ok3;
}

bool CaseSetPipeline(int fd) {
    // Single-stage Gemm pipeline. Exercises the 324-byte SetPipelinePayload wire path.
    SetPipelinePayload sp{};
    sp.n_stages = 1;
    sp.stages[0].func = FuncType::Gemm;
    sp.stages[0].directive = DirectiveType::Standard2D;
    sp.stages[0].dep = StageDependency::TileLocal;
    if (!SendReq(fd, IpcRequestType::SetPipeline, &sp, sizeof(sp))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc set-pipeline] 1-stage Gemm status=%u (%s) %s\n", status,
                payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                ok ? "PASS" : "FAIL");
    return ok;
}

bool RunCase(int fd, const std::string& name) {
    if (name == "ping")          return CasePing(fd);
    if (name == "submit-fetch")  return CaseSubmitFetch(fd);
    if (name == "update-config") return CaseUpdateConfig(fd);
    if (name == "set-pipeline")  return CaseSetPipeline(fd);
    std::fprintf(stderr, "[ipc-e2e] unknown case: %s\n", name.c_str());
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < (int)(N_DEVICES + 2)) { PrintUsage(argv[0]); return 1; }

    int gpu_ids[N_DEVICES];
    for (int i = 0; i < (int)N_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) { PrintUsage(argv[0]); return 1; }
    }

    std::vector<std::string> cases;
    for (int i = (int)N_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") { for (const char* c : kAllCases) cases.emplace_back(c); }
        else if (arg == "--case" && i + 1 < argc) { cases.emplace_back(argv[++i]); }
        else { PrintUsage(argv[0]); return 1; }
    }
    if (cases.empty()) { for (const char* c : kAllCases) cases.emplace_back(c); }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids)) {
        std::cerr << "[ipc-e2e] Failed to initialize" << std::endl;
        return 1;
    }
    scheduler.LaunchAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    if (!scheduler.StartIpcServer(kSocketPath)) {
        std::cerr << "[ipc-e2e] Failed to start IPC server" << std::endl;
        scheduler.Shutdown();
        return 1;
    }

    int fd = ConnectClient(kSocketPath);
    if (fd < 0) {
        std::cerr << "[ipc-e2e] client connect failed: " << std::strerror(errno) << std::endl;
        scheduler.Shutdown();
        return 1;
    }

    bool all_passed = true;
    for (const std::string& c : cases) {
        std::cout << "[ipc-e2e] RUN " << c << std::endl;
        bool passed = RunCase(fd, c);
        std::cout << "[ipc-e2e] RESULT " << c << " " << (passed ? "PASS" : "FAIL") << std::endl;
        all_passed = all_passed && passed;
    }

    ::close(fd);
    scheduler.Shutdown();
    std::cout << "[ipc-e2e] " << (all_passed ? "ALL PASS" : "FAILURES PRESENT") << std::endl;
    return all_passed ? 0 : 1;
}
