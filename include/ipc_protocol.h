#ifndef IPC_PROTOCOL_H
#define IPC_PROTOCOL_H

// Phase 4.5 — Unix Domain Socket wire protocol for tapid.
//
// Fixed 12-byte header framing, magic-prefixed. All multi-byte fields are
// native byte order (localhost IPC only). Control-plane payloads reuse the
// exact structs from buffer_types.cuh (SetPipelinePayload, UpdateDirectivePayload,
// UpdateConfigPayload) so the wire format is byte-identical to the in-process
// HostCommand payload format — the server casts payload bytes and forwards them.
//
// If TCP transport is ever added, switch both sides to network byte order.

#include <cstdint>

#include "buffer_types.cuh"  // StageDirective, *Payload structs, HostCommandResult

static constexpr uint32_t IPC_MAGIC = 0x54415049u;  // "TAPI"

enum class IpcRequestType : uint8_t {
    SubmitToken     = 0x01,
    SetPipeline     = 0x02,
    UpdateDirective = 0x03,
    UpdateConfig    = 0x04,
    FetchResult     = 0x05,
    Ping            = 0x06,
    Shutdown        = 0x07,
    SetProgram      = 0x08,   // Step 2: install a flat pc-program (SetProgramPayload)
    SubmitTokenTyped = 0x09,  // #71: SubmitToken carrying an explicit element dtype
    // Reserved ABI ids (#89). Handlers are intentionally not implemented in
    // this PR; future IPC binding must define pointer ownership/transport.
    BindWeights      = 0x0A,
    WeightsBound     = 0x0B,
};

enum class IpcStatus : uint8_t {
    Ok      = 0x00,
    Timeout = 0x01,
    Error   = 0x02,
    Pong    = 0x03,
};

// All IPC header/payload structs are packed to 1-byte alignment so their C
// layout matches the Python client's struct format strings (which use "=",
// standard size, no alignment). Without this, uint64+uint32 would pad to 16
// bytes on the C side while Python packs 12 — a silent wire mismatch.
#pragma pack(push, 1)

// 12-byte header. Layout: uint32 + uint8 + uint8[3] pad + uint32.
struct IpcRequestHeader {
    uint32_t magic;        // IPC_MAGIC
    uint8_t  type;         // IpcRequestType
    uint8_t  _pad[3];
    uint32_t payload_len;  // bytes following this header
};
static_assert(sizeof(IpcRequestHeader) == 12, "IpcRequestHeader must be 12 bytes");

struct IpcResponseHeader {
    uint32_t magic;        // IPC_MAGIC
    uint8_t  status;       // IpcStatus
    uint8_t  _pad[3];
    uint32_t payload_len;
};
static_assert(sizeof(IpcResponseHeader) == 12, "IpcResponseHeader must be 12 bytes");

// SUBMIT_TOKEN payload: this header, then n_floats * float32 immediately after.
// Both submit forms answer IpcStatus::Ok (queued) or IpcStatus::Error + a message
// and queue nothing: an invalid runtime shape, or no execution plan installed —
// the daemon starts with no program and an empty pipeline, so a client must
// SET_PIPELINE (or SET_PROGRAM) before its first submit.
struct IpcSubmitTokenPayload {
    uint64_t request_id;   // client-chosen; key for later FETCH_RESULT
    uint32_t rows;         // runtime-active rows
    uint32_t cols;         // runtime-active columns
    uint32_t expert_hint;  // routing hint, passed straight to SubmitToken
    uint32_t n_floats;     // number of float32 that follow
};
static_assert(sizeof(IpcSubmitTokenPayload) == 24, "IpcSubmitTokenPayload must be 24 bytes");

// SUBMIT_TOKEN_TYPED payload: this header, then n_elems * element_size bytes.
//
// A separate request type keeps the dtype/element-size contract explicit. Both
// submit forms carry rows and cols; neither infers an active shape from n_elems.
struct IpcSubmitTokenTypedPayload {
    uint64_t request_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t expert_hint;
    uint32_t n_elems;       // element COUNT, not bytes
    uint32_t dtype;         // DType code; 0 == F32
    uint32_t element_size;  // bytes per element; sent explicitly so the server never
                            // has to agree with the client about a table
};
static_assert(sizeof(IpcSubmitTokenTypedPayload) == 32,
              "IpcSubmitTokenTypedPayload must be 32 bytes");

// FETCH_RESULT request payload.
struct IpcFetchResultRequest {
    uint64_t request_id;
    uint32_t timeout_ms;
};
static_assert(sizeof(IpcFetchResultRequest) == 12, "IpcFetchResultRequest must be 12 bytes");

// FETCH_RESULT OK response payload: this header, then n_floats * float32.
struct IpcFetchResultResponse {
    uint64_t request_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_floats;
};
static_assert(sizeof(IpcFetchResultResponse) == 20, "IpcFetchResultResponse must be 20 bytes");

#pragma pack(pop)

#endif  // IPC_PROTOCOL_H
