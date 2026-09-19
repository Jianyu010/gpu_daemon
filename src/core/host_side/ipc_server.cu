// Phase 4.5 — IpcServer implementation.
//
// Unix Domain Socket server. Accept loop spawns one detached handler thread per
// client. Each handler reads framed requests and dispatches to HostScheduler.
// All payloads reuse buffer_types.cuh structs verbatim (byte-identical wire format).

#include "core/host_side/ipc_server.cuh"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "core/shared/ipc_protocol.h"
#include "core/host_side/host_scheduler.cuh"

namespace {

// Submit refused because no program / pipeline is installed on every device
// (TensorShapeStatus::NoExecutionPlan). Rides the existing IpcStatus::Error frame;
// the client sees this text (DaemonClient raises it as RuntimeError).
constexpr const char* kNoExecutionPlanError =
    "SubmitToken refused: no execution plan installed "
    "(call set_program or set_pipeline first)";

// Read exactly n bytes into buf. Returns false on EOF or error.
bool ReadExact(int fd, void* buf, size_t n) {
    size_t done = 0;
    char* p = static_cast<char*>(buf);
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r == 0) return false;                  // peer closed
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

// Write exactly n bytes from buf. Returns false on error.
bool WriteExact(int fd, const void* buf, size_t n) {
    size_t done = 0;
    const char* p = static_cast<const char*>(buf);
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

}  // namespace

IpcServer::IpcServer(HostScheduler* sched, std::string socket_path)
    : sched_(sched), socket_path_(std::move(socket_path)) {}

IpcServer::~IpcServer() { Stop(); }

bool IpcServer::Start() {
    server_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        std::fprintf(stderr, "[IpcServer] socket() failed: %s\n", std::strerror(errno));
        return false;
    }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path_.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "[IpcServer] socket path too long: %s\n", socket_path_.c_str());
        ::close(server_fd_);
        server_fd_ = -1;
        return false;
    }
    std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

    ::unlink(socket_path_.c_str());  // remove stale socket file if present

    if (::bind(server_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "[IpcServer] bind(%s) failed: %s\n",
                     socket_path_.c_str(), std::strerror(errno));
        ::close(server_fd_);
        server_fd_ = -1;
        return false;
    }

    if (::listen(server_fd_, 16) < 0) {
        std::fprintf(stderr, "[IpcServer] listen() failed: %s\n", std::strerror(errno));
        ::close(server_fd_);
        server_fd_ = -1;
        ::unlink(socket_path_.c_str());
        return false;
    }

    running_.store(true);
    accept_thread_ = std::thread(&IpcServer::AcceptLoop, this);
    std::printf("[IpcServer] listening on %s\n", socket_path_.c_str());
    return true;
}

void IpcServer::Stop() {
    if (!running_.exchange(false)) {
        // Not running. Still ensure fd/file cleaned up if Start partially ran.
        if (server_fd_ >= 0) { ::close(server_fd_); server_fd_ = -1; }
        return;
    }
    // Close listening fd to unblock accept()/select() in AcceptLoop.
    if (server_fd_ >= 0) { ::shutdown(server_fd_, SHUT_RDWR); ::close(server_fd_); server_fd_ = -1; }
    if (accept_thread_.joinable()) accept_thread_.join();
    ::unlink(socket_path_.c_str());
    std::printf("[IpcServer] stopped\n");
}

void IpcServer::AcceptLoop() {
    while (running_.load()) {
        // select() with timeout so Stop() is noticed promptly even without a
        // pending connection.
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(server_fd_, &rfds);
        struct timeval tv{1, 0};
        int sel = ::select(server_fd_ + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;  // timeout (0) or error (-1, e.g. fd closed on Stop)

        int client_fd = ::accept(server_fd_, nullptr, nullptr);
        if (client_fd < 0) continue;

        std::thread([this, client_fd]() { HandleClient(client_fd); }).detach();
    }
}

bool IpcServer::ReadFrame(int fd, uint8_t& type, std::vector<uint8_t>& payload) {
    IpcRequestHeader hdr{};
    if (!ReadExact(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != IPC_MAGIC) {
        std::fprintf(stderr, "[IpcServer] bad magic 0x%08x\n", hdr.magic);
        return false;
    }
    type = hdr.type;
    payload.resize(hdr.payload_len);
    if (hdr.payload_len == 0) return true;
    return ReadExact(fd, payload.data(), hdr.payload_len);
}

bool IpcServer::WriteFrame(int fd, uint8_t status, const void* data, size_t len) {
    IpcResponseHeader hdr{};
    hdr.magic = IPC_MAGIC;
    hdr.status = status;
    hdr.payload_len = static_cast<uint32_t>(len);
    if (!WriteExact(fd, &hdr, sizeof(hdr))) return false;
    if (len == 0) return true;
    return WriteExact(fd, data, len);
}

bool IpcServer::WriteError(int fd, const char* msg) {
    return WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Error), msg, std::strlen(msg) + 1);
}

void IpcServer::WriteResult(int fd, HostCommandResult r) {
    if (r == HostCommandResult::Ok) {
        WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Ok), nullptr, 0);
        return;
    }
    const char* name =
        r == HostCommandResult::InvalidType    ? "InvalidType" :
        r == HostCommandResult::InvalidPayload ? "InvalidPayload" :
        r == HostCommandResult::Timeout        ? "Timeout" : "Pending";
    WriteError(fd, name);
}

void IpcServer::HandleClient(int fd) {
    uint8_t type = 0;
    std::vector<uint8_t> payload;

    while (running_.load() && ReadFrame(fd, type, payload)) {
        switch (static_cast<IpcRequestType>(type)) {

        case IpcRequestType::Ping:
            WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Pong), nullptr, 0);
            break;

        case IpcRequestType::SubmitToken: {
            if (payload.size() < sizeof(IpcSubmitTokenPayload)) {
                WriteError(fd, "SubmitToken payload too small");
                break;
            }
            auto* p = reinterpret_cast<IpcSubmitTokenPayload*>(payload.data());
            const size_t need = sizeof(IpcSubmitTokenPayload) +
                                static_cast<size_t>(p->n_floats) * sizeof(float);
            if (payload.size() < need) {
                WriteError(fd, "SubmitToken float data truncated");
                break;
            }
            const float* data = reinterpret_cast<const float*>(
                payload.data() + sizeof(IpcSubmitTokenPayload));
            const TensorShapeStatus shape = sched_->SubmitToken(
                p->request_id, data, p->n_floats, p->rows, p->cols,
                p->expert_hint);
            if (shape == TensorShapeStatus::NoExecutionPlan) {
                WriteError(fd, kNoExecutionPlanError);
                break;
            }
            if (shape != TensorShapeStatus::Ok) {
                WriteError(fd, "SubmitToken invalid runtime shape");
                break;
            }
            WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Ok), nullptr, 0);  // ack
            break;
        }

        // #71: same as SubmitToken, but the client states the element dtype.
        //
        // The raw storage dtype now reaches the terminal DataBlock and every SOP stage.
        case IpcRequestType::SubmitTokenTyped: {
            if (payload.size() < sizeof(IpcSubmitTokenTypedPayload)) {
                WriteError(fd, "SubmitTokenTyped payload too small");
                break;
            }
            auto* p = reinterpret_cast<IpcSubmitTokenTypedPayload*>(payload.data());
            const DType dt = (p->dtype <= (uint32_t)DType::U8) ? (DType)p->dtype : DType::F32;
            if (p->element_size != DTypeBytes(dt)) {
                WriteError(fd, "SubmitTokenTyped element_size disagrees with dtype");
                break;
            }
            const size_t need = sizeof(IpcSubmitTokenTypedPayload) +
                                static_cast<size_t>(p->n_elems) * p->element_size;
            if (payload.size() < need) {
                WriteError(fd, "SubmitTokenTyped element data truncated");
                break;
            }
            if (dt != DType::F32 && dt != DType::BF16) {
                WriteError(fd, "SubmitTokenTyped: only F32 and BF16 are accepted today");
                break;
            }
            const void* data = payload.data() + sizeof(IpcSubmitTokenTypedPayload);
            const TensorShapeStatus shape = sched_->SubmitTokenTyped(
                p->request_id, data, p->n_elems, dt, p->rows,
                p->cols, p->expert_hint);
            if (shape == TensorShapeStatus::NoExecutionPlan) {
                WriteError(fd, kNoExecutionPlanError);
                break;
            }
            if (shape != TensorShapeStatus::Ok) {
                WriteError(fd, "SubmitTokenTyped invalid runtime shape");
                break;
            }
            WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Ok), nullptr, 0);
            break;
        }

        case IpcRequestType::FetchResult: {
            if (payload.size() < sizeof(IpcFetchResultRequest)) {
                WriteError(fd, "FetchResult payload too small");
                break;
            }
            auto* p = reinterpret_cast<IpcFetchResultRequest*>(payload.data());
            std::vector<float> result;
            std::vector<TokenId> token_ids;
            uint32_t rows = 0;
            uint32_t cols = 0;
            const bool fetched = sched_->FetchResultWithTokenIds(
                p->request_id, result, token_ids, rows, cols,
                std::chrono::milliseconds(p->timeout_ms));
            if (!fetched) {
                WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Timeout), nullptr, 0);
                break;
            }
            IpcFetchResultResponse rh{p->request_id, rows, cols,
                                      static_cast<uint32_t>(result.size())};
            std::vector<uint8_t> out(sizeof(rh) + result.size() * sizeof(float));
            std::memcpy(out.data(), &rh, sizeof(rh));
            std::memcpy(out.data() + sizeof(rh), result.data(),
                        result.size() * sizeof(float));
            WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Ok), out.data(), out.size());
            break;
        }

        case IpcRequestType::SetPipeline: {
            if (payload.size() < sizeof(SetPipelinePayload)) {
                WriteError(fd, "SetPipeline payload size mismatch");
                break;
            }
            auto* p = reinterpret_cast<SetPipelinePayload*>(payload.data());
            uint32_t n = p->n_stages;
            if (n > MAX_PIPELINE_STAGES) {
                WriteError(fd, "SetPipeline n_stages exceeds MAX_PIPELINE_STAGES");
                break;
            }
            std::vector<StageDirective> stages(p->stages, p->stages + n);
            HostCommandResult r = sched_->set_pipeline(
                stages, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case IpcRequestType::SetProgram: {
            constexpr size_t kLegacySetProgramBytes =
                8u + 3u * sizeof(ProgramSection);
            if (payload.size() != sizeof(SetProgramPayload) &&
                payload.size() != kLegacySetProgramBytes) {
                WriteError(fd, "SetProgram payload size mismatch");
                break;
            }
            SetProgramPayload normalized{};
            std::memcpy(&normalized, payload.data(), payload.size());
            if ((payload.size() == kLegacySetProgramBytes &&
                 normalized.n_sections > 3u) ||
                normalized.n_sections > MAX_PROGRAM_SECTIONS) {
                WriteError(fd, "SetProgram n_sections exceeds MAX_PROGRAM_SECTIONS");
                break;
            }
            HostCommandResult r = sched_->set_program(
                normalized, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case IpcRequestType::UpdateDirective: {
            if (payload.size() < sizeof(UpdateDirectivePayload)) {
                WriteError(fd, "UpdateDirective payload size mismatch");
                break;
            }
            auto* p = reinterpret_cast<UpdateDirectivePayload*>(payload.data());
            HostCommandResult r = sched_->update_directive(
                p->stage_idx, p->directive, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case IpcRequestType::UpdateConfig: {
            if (payload.size() < sizeof(UpdateConfigPayload)) {
                WriteError(fd, "UpdateConfig payload size mismatch");
                break;
            }
            auto* p = reinterpret_cast<UpdateConfigPayload*>(payload.data());
            HostCommandResult r = sched_->update_config(
                p->field, p->value, std::chrono::milliseconds(1000));
            WriteResult(fd, r);
            break;
        }

        case IpcRequestType::Shutdown:
            WriteFrame(fd, static_cast<uint8_t>(IpcStatus::Ok), nullptr, 0);
            shutdown_requested_.store(true);
            ::close(fd);
            return;  // close this connection; daemon main loop will tear down

        default:
            WriteError(fd, "unknown request type");
            break;
        }
    }
    ::close(fd);
}
