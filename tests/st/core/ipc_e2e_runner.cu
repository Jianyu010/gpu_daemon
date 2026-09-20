// Phase 4.5 IPC E2E runner — exercises the Unix Domain Socket path on Node_H200.
//
// Usage: ./ipc_e2e_runner <gpu0> ... <gpuN> [--case <name> | --all]
// Cases: ping, submit-no-plan, submit-fetch, concurrent, update-config,
//        update-directive, set-pipeline, fetch-timeout, bad-frame, shutdown
//
// Starts a real HostScheduler + IpcServer in-process on a temp socket, then opens
// a raw AF_UNIX client socket and drives requests through the wire protocol —
// the same bytes a Python DaemonClient would send.

#include "models/workerop/common/op_ids.cuh"
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "core/shared/config.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "core/shared/ipc_protocol.h"

namespace {

constexpr const char* kSocketPath = "/tmp/tapid_ipc_e2e.sock";

// Order matters:
//  - "submit-no-plan" runs before anything is installed: core ships no default
//    pipeline, so a submit is refused until a client installs one.
//  - data-submitting cases (submit-fetch, concurrent) install the one-stage
//    MatrixSum pipeline over the wire themselves (as any client must) and run
//    BEFORE the directive/pipeline mutations, so they can't be tripped by
//    unsupported ops (Softmax tile-independence = Gap D, RowReduce = reserved).
//  - "shutdown" must run last (it flips the server's shutdown flag).
constexpr const char* kAllCases[] = {
    "ping", "submit-no-plan", "submit-fetch", "concurrent", "update-config",
    "update-directive", "set-pipeline", "fetch-timeout", "bad-frame", "shutdown",
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s <gpu0> ... <gpuN> [--case <name> | --all]\n"
        "Cases: ping, submit-no-plan, submit-fetch, update-config, update-directive,\n"
        "       set-pipeline, fetch-timeout, bad-frame, concurrent, shutdown\n",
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

// Core ships no default pipeline: a client installs what it wants to run before
// submitting (with nothing installed the submit is refused — submit-no-plan).
// This is the one-stage MatrixSum recipe (out = in + expert matrix) that used to
// be core's startup default; zero logical extents preserve the admitted rectangle.
bool InstallMatrixSumPipeline(int fd, const char* who) {
    SetPipelinePayload sp{};
    sp.n_stages = 1;
    sp.stages[0].func = common_op::MatrixSum;
    sp.stages[0].shape = StageShape::Uniform;
    sp.stages[0].dep = StageDependency::TileLocal;
    sp.stages[0].params.gemm = {0u, 0u, 0u, 1u};
    if (!SendReq(fd, IpcRequestType::SetPipeline, &sp, sizeof(sp))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    const bool ok = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc %s] set_pipeline(MatrixSum) status=%u (%s) %s\n", who, status,
                payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                ok ? "OK" : "FAIL");
    return ok;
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

bool ExpectNoPlanError(int fd, IpcRequestType type, const void* payload,
                       size_t payload_size, const char* form) {
    if (!SendReq(fd, type, payload, payload_size)) return false;
    uint8_t status;
    std::vector<uint8_t> response;
    if (!RecvResp(fd, status, response)) return false;
    const std::string msg = response.empty()
        ? std::string() : std::string(reinterpret_cast<const char*>(response.data()));
    const bool ok = status == static_cast<uint8_t>(IpcStatus::Error) &&
                    msg.find("no execution plan") != std::string::npos;
    std::printf("[ipc submit-no-plan:%s] status=%u (%s) %s\n", form, status,
                msg.c_str(), ok ? "PASS (refused)" : "FAIL");
    return ok;
}

// Nothing installed yet (no program, empty PipelineDescriptor): the server must
// refuse the submit with an explicit IpcStatus::Error naming the cause, instead
// of acking a batch nothing could ever issue. Both wire submit forms are checked
// independently. Must run before any set_* case.
bool CaseSubmitNoPlan(int fd, HostScheduler& sched) {
    if (sched.HasExecutionPlan()) {
        std::printf("[ipc submit-no-plan] a program/pipeline is already installed — "
                    "run this case before any set_pipeline/set_program case FAIL\n");
        return false;
    }
    const uint32_t rows = 1u, cols = 4u, n = rows * cols;
    std::vector<uint8_t> buf(sizeof(IpcSubmitTokenPayload) + (size_t)n * sizeof(float));
    auto* p = reinterpret_cast<IpcSubmitTokenPayload*>(buf.data());
    p->request_id = 0x4950'00FFULL;
    p->rows = rows;
    p->cols = cols;
    p->expert_hint = 1u;
    p->n_floats = n;
    const std::vector<float> data(n, TEST_INPUT_VALUE);
    std::memcpy(buf.data() + sizeof(IpcSubmitTokenPayload), data.data(),
                (size_t)n * sizeof(float));
    const bool untyped_ok = ExpectNoPlanError(
        fd, IpcRequestType::SubmitToken, buf.data(), buf.size(), "untyped");

    std::vector<uint8_t> typed_buf(
        sizeof(IpcSubmitTokenTypedPayload) + (size_t)n * sizeof(float));
    auto* typed = reinterpret_cast<IpcSubmitTokenTypedPayload*>(typed_buf.data());
    typed->request_id = 0x4950'00FEULL;
    typed->rows = rows;
    typed->cols = cols;
    typed->expert_hint = 1u;
    typed->n_elems = n;
    typed->dtype = static_cast<uint32_t>(DType::F32);
    typed->element_size = sizeof(float);
    std::memcpy(typed_buf.data() + sizeof(IpcSubmitTokenTypedPayload), data.data(),
                (size_t)n * sizeof(float));
    const bool typed_ok = ExpectNoPlanError(
        fd, IpcRequestType::SubmitTokenTyped, typed_buf.data(), typed_buf.size(), "typed");

    const bool still_empty = !sched.HasExecutionPlan();
    if (!still_empty) {
        std::printf("[ipc submit-no-plan] a submit unexpectedly installed a plan FAIL\n");
    }
    return untyped_ok && typed_ok && still_empty;
}

bool CaseSubmitFetch(int fd) {
    if (!InstallMatrixSumPipeline(fd, "submit")) return false;
    // Match the phase4 hotspot shape so the GPU pipeline produces a result.
    const uint32_t rows = (uint32_t)N_TOKEN_BUFFER;
    const uint32_t cols = (uint32_t)EXPERT_DIM_0;
    const uint32_t n = rows * cols;
    const uint64_t req_id = 0x4950'0001ULL;  // "IP..1"
    std::vector<float> data(n, TEST_INPUT_VALUE);

    std::vector<uint8_t> buf(sizeof(IpcSubmitTokenPayload) + (size_t)n * sizeof(float));
    auto* p = reinterpret_cast<IpcSubmitTokenPayload*>(buf.data());
    p->request_id = req_id;
    p->rows = rows;
    p->cols = cols;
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
    bool size_ok = (got == (size_t)rh->n_floats * sizeof(float)) &&
                   rh->n_floats == rh->rows * rh->cols &&
                   rh->rows == rows && rh->cols == cols;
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

bool CaseUpdateDirective(int fd) {
    // update_directive patches an installed stage; there is none by default.
    if (!InstallMatrixSumPipeline(fd, "update-directive")) return false;
    // Patch stage 0 to a Gemm/RowReduce directive with explicit tile params.
    UpdateDirectivePayload ud{};
    ud.stage_idx = 0;
    ud.directive.func = common_op::Gemm;
    ud.directive.shape = StageShape::RowReduce;
    ud.directive.dep = StageDependency::TileLocal;
    ud.directive.params.gemm = {128u, 64u, 32u, 1u};
    if (!SendReq(fd, IpcRequestType::UpdateDirective, &ud, sizeof(ud))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc update-directive] stage0 Gemm/RowReduce status=%u (%s) %s\n", status,
                payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                ok ? "PASS" : "FAIL");
    return ok;
}

// Multi-stage SetPipeline + readback: verify the descriptor actually changed
// (n_stages, first func, and version bump) on every device.
bool CaseSetPipeline(int fd, HostScheduler& sched) {
    uint32_t ver_before = 0;
    sched.ReadAgentPipeline(0, &ver_before, nullptr, nullptr);

    SetPipelinePayload sp{};
    sp.n_stages = 3;
    const FuncType funcs[3] = {common_op::Gemm, common_op::Softmax, common_op::GELU};
    const StageShape shapes[3] = {
        StageShape::Uniform, StageShape::RowReduce, StageShape::Uniform};
    // A contiguous run of non-FullBarrier stages must not exceed
    // MAX_BARRIER_FREE_DEPTH (=2). Break the run with a FullBarrier on stage 1.
    const StageDependency deps[3] = {
        StageDependency::TileLocal,
        StageDependency::FullBarrier,
        StageDependency::TileLocal,
    };
    for (int i = 0; i < 3; i++) {
        sp.stages[i].func = funcs[i];
        sp.stages[i].shape = shapes[i];
        sp.stages[i].dep = deps[i];
    }
    if (!SendReq(fd, IpcRequestType::SetPipeline, &sp, sizeof(sp))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    bool ack_ok = status == static_cast<uint8_t>(IpcStatus::Ok);
    std::printf("[ipc set-pipeline] 3-stage status=%u (%s) %s\n", status,
                payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                ack_ok ? "PASS" : "FAIL");
    if (!ack_ok) return false;

    // Readback on every device — confirms the descriptor was applied, not just acked.
    bool readback_ok = true;
    for (int dev = 0; dev < (int)MAX_DEVICES; dev++) {
        uint32_t ver = 0, n = 0; FuncType first = common_op::MatrixSum;
        sched.ReadAgentPipeline(dev, &ver, &n, &first);
        bool dev_ok = (n == 3) && (first == common_op::Gemm) && (ver > ver_before);
        std::printf("[ipc set-pipeline] readback dev%d n_stages=%u first=%d version=%u (was %u) %s\n",
                    dev, n, (int)first, ver, ver_before, dev_ok ? "PASS" : "FAIL");
        readback_ok = readback_ok && dev_ok;
    }
    return readback_ok;
}

bool CaseFetchTimeout(int fd) {
    // Fetch a request_id that was never submitted -> server blocks then TIMEOUT.
    IpcFetchResultRequest fr{0xDEAD'BEEFULL, 500u};
    if (!SendReq(fd, IpcRequestType::FetchResult, &fr, sizeof(fr))) return false;
    uint8_t status; std::vector<uint8_t> payload;
    if (!RecvResp(fd, status, payload)) return false;
    bool ok = status == static_cast<uint8_t>(IpcStatus::Timeout);
    std::printf("[ipc fetch-timeout] unknown id -> status=%u %s\n", status,
                ok ? "PASS (Timeout)" : "FAIL");
    return ok;
}

bool CaseBadFrame(const std::string& path) {
    bool pass = true;

    // (a) Valid magic, unknown request type -> server replies Error, keeps connection.
    {
        int f = ConnectClient(path);
        if (f < 0) return false;
        IpcRequestHeader hdr{};
        hdr.magic = IPC_MAGIC;
        hdr.type = 0x7F;  // unknown
        hdr.payload_len = 0;
        WriteAll(f, &hdr, sizeof(hdr));
        uint8_t status; std::vector<uint8_t> payload;
        bool got = RecvResp(f, status, payload);
        bool ok = got && status == static_cast<uint8_t>(IpcStatus::Error);
        std::printf("[ipc bad-frame] unknown-type -> status=%u (%s) %s\n",
                    got ? status : 255,
                    payload.empty() ? "" : reinterpret_cast<const char*>(payload.data()),
                    ok ? "PASS" : "FAIL");
        pass = pass && ok;
        ::close(f);
    }

    // (b) Bad magic -> server drops the connection (no valid response).
    {
        int f = ConnectClient(path);
        if (f < 0) return false;
        IpcRequestHeader hdr{};
        hdr.magic = 0xBADCAFE;
        hdr.type = static_cast<uint8_t>(IpcRequestType::Ping);
        hdr.payload_len = 0;
        WriteAll(f, &hdr, sizeof(hdr));
        IpcResponseHeader resp{};
        bool got = ReadAll(f, &resp, sizeof(resp));  // expect EOF (false)
        bool ok = !got;
        std::printf("[ipc bad-frame] bad-magic -> connection %s %s\n",
                    ok ? "closed" : "stayed open", ok ? "PASS" : "FAIL");
        pass = pass && ok;
        ::close(f);
    }
    return pass;
}

// Two concurrent clients each submit a distinct request_id and fetch their own
// result. Verifies ResultStore isolation (request_id keying) under concurrency.
bool CaseConcurrent(int fd, const std::string& path) {
    if (!InstallMatrixSumPipeline(fd, "concurrent")) return false;
    const uint32_t rows = (uint32_t)N_TOKEN_BUFFER;
    const uint32_t cols = (uint32_t)EXPERT_DIM_0;
    const uint32_t n = rows * cols;
    std::atomic<int> ok_count{0};

    auto worker = [&](uint64_t req_id, uint32_t expert) {
        int f = ConnectClient(path);
        if (f < 0) return;
        // ping first
        if (!SendReq(f, IpcRequestType::Ping, nullptr, 0)) { ::close(f); return; }
        uint8_t st; std::vector<uint8_t> pl;
        if (!RecvResp(f, st, pl) || st != static_cast<uint8_t>(IpcStatus::Pong)) { ::close(f); return; }

        std::vector<uint8_t> buf(sizeof(IpcSubmitTokenPayload) + (size_t)n * sizeof(float));
        auto* p = reinterpret_cast<IpcSubmitTokenPayload*>(buf.data());
        p->request_id = req_id; p->rows = rows; p->cols = cols;
        p->expert_hint = expert; p->n_floats = n;
        std::vector<float> data(n, TEST_INPUT_VALUE);
        std::memcpy(buf.data() + sizeof(IpcSubmitTokenPayload), data.data(),
                    (size_t)n * sizeof(float));
        if (!SendReq(f, IpcRequestType::SubmitToken, buf.data(), buf.size())) { ::close(f); return; }
        if (!RecvResp(f, st, pl) || st != static_cast<uint8_t>(IpcStatus::Ok)) { ::close(f); return; }

        IpcFetchResultRequest fr{req_id, 20000u};
        if (!SendReq(f, IpcRequestType::FetchResult, &fr, sizeof(fr))) { ::close(f); return; }
        if (!RecvResp(f, st, pl) || st != static_cast<uint8_t>(IpcStatus::Ok)) { ::close(f); return; }
        if (pl.size() >= sizeof(IpcFetchResultResponse)) {
            auto* rh = reinterpret_cast<IpcFetchResultResponse*>(pl.data());
            if (rh->request_id == req_id && rh->n_floats > 0) ok_count.fetch_add(1);
        }
        ::close(f);
    };

    std::printf("[ipc concurrent] launching 2 clients (distinct request_ids)...\n");
    std::thread t1(worker, 0xC0DE'0001ULL, 1u);
    std::thread t2(worker, 0xC0DE'0002ULL, 2u);
    t1.join();
    t2.join();
    bool ok = ok_count.load() == 2;
    std::printf("[ipc concurrent] %d/2 clients got their own correct result %s\n",
                ok_count.load(), ok ? "PASS" : "FAIL");
    return ok;
}

// Sends a SHUTDOWN frame on a dedicated connection and verifies the server set
// its shutdown flag. Runs last. Does NOT call scheduler.Shutdown() — main does.
bool CaseShutdown(const std::string& path, HostScheduler& sched) {
    int f = ConnectClient(path);
    if (f < 0) return false;
    if (!SendReq(f, IpcRequestType::Shutdown, nullptr, 0)) { ::close(f); return false; }
    uint8_t status; std::vector<uint8_t> payload;
    bool got = RecvResp(f, status, payload);
    ::close(f);
    bool ack_ok = got && status == static_cast<uint8_t>(IpcStatus::Ok);

    // Flag is set on the server thread; poll briefly.
    bool flag_ok = false;
    for (int i = 0; i < 50 && !flag_ok; i++) {
        flag_ok = sched.IpcShutdownRequested();
        if (!flag_ok) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::printf("[ipc shutdown] ack=%s flag=%s %s\n",
                ack_ok ? "Ok" : "bad", flag_ok ? "set" : "unset",
                (ack_ok && flag_ok) ? "PASS" : "FAIL");
    return ack_ok && flag_ok;
}

bool RunCase(int fd, const std::string& path, HostScheduler& sched, const std::string& name) {
    if (name == "ping")             return CasePing(fd);
    if (name == "submit-no-plan")   return CaseSubmitNoPlan(fd, sched);
    if (name == "submit-fetch")     return CaseSubmitFetch(fd);
    if (name == "update-config")    return CaseUpdateConfig(fd);
    if (name == "update-directive") return CaseUpdateDirective(fd);
    if (name == "set-pipeline")     return CaseSetPipeline(fd, sched);
    if (name == "fetch-timeout")    return CaseFetchTimeout(fd);
    if (name == "bad-frame")        return CaseBadFrame(path);
    if (name == "concurrent")       return CaseConcurrent(fd, path);
    if (name == "shutdown")         return CaseShutdown(path, sched);
    std::fprintf(stderr, "[ipc-e2e] unknown case: %s\n", name.c_str());
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < (int)(MAX_DEVICES + 2)) { PrintUsage(argv[0]); return 1; }

    int gpu_ids[MAX_DEVICES];
    for (int i = 0; i < (int)MAX_DEVICES; i++) {
        gpu_ids[i] = std::atoi(argv[i + 1]);
        if (gpu_ids[i] < 0) { PrintUsage(argv[0]); return 1; }
    }

    std::vector<std::string> cases;
    for (int i = (int)MAX_DEVICES + 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--all") { for (const char* c : kAllCases) cases.emplace_back(c); }
        else if (arg == "--case" && i + 1 < argc) { cases.emplace_back(argv[++i]); }
        else { PrintUsage(argv[0]); return 1; }
    }
    if (cases.empty()) { for (const char* c : kAllCases) cases.emplace_back(c); }

    HostScheduler scheduler;
    if (!scheduler.Initialize(gpu_ids, (uint32_t)MAX_DEVICES, /*synthetic_experts=*/true)) {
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
        bool passed = RunCase(fd, kSocketPath, scheduler, c);
        std::cout << "[ipc-e2e] RESULT " << c << " " << (passed ? "PASS" : "FAIL") << std::endl;
        all_passed = all_passed && passed;
    }

    ::close(fd);
    scheduler.Shutdown();
    std::cout << "[ipc-e2e] " << (all_passed ? "ALL PASS" : "FAILURES PRESENT") << std::endl;
    return all_passed ? 0 : 1;
}
