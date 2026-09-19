#ifndef TAPID_COORDINATION_CUH
#define TAPID_COORDINATION_CUH

#include <type_traits>

#include <cuda_runtime.h>

#include "core/shared/buffer_types.cuh"
#include "tapid/registry.cuh"

namespace tapid {

template <typename T>
__host__ __device__ inline T& CoordUserView(uint32_t (&user)[COORD_USER_WORDS])
{
    static_assert(sizeof(T) <= COORD_USER_WORDS * sizeof(uint32_t),
                  "coord user view exceeds COORD_USER_WORDS");
    static_assert(alignof(T) <= alignof(uint32_t),
                  "coord user view needs stronger alignment than raw ABI words");
    return *reinterpret_cast<T*>(user);
}

template <typename T>
__host__ __device__ inline const T& CoordUserView(const uint32_t (&user)[COORD_USER_WORDS])
{
    static_assert(sizeof(T) <= COORD_USER_WORDS * sizeof(uint32_t),
                  "coord user view exceeds COORD_USER_WORDS");
    static_assert(alignof(T) <= alignof(uint32_t),
                  "coord user view needs stronger alignment than raw ABI words");
    return *reinterpret_cast<const T*>(user);
}

template <typename T>
__host__ __device__ inline T& HostSignalView(uint32_t (&payload)[HOST_SIGNAL_PAYLOAD_WORDS])
{
    static_assert(sizeof(T) <= HOST_SIGNAL_PAYLOAD_WORDS * sizeof(uint32_t),
                  "host signal view exceeds HOST_SIGNAL_PAYLOAD_WORDS");
    static_assert(alignof(T) <= alignof(uint32_t),
                  "host signal view needs stronger alignment than raw ABI words");
    return *reinterpret_cast<T*>(payload);
}

struct ExpertHotspotEvent {
    uint32_t expert_id;
};

struct KvEvictEvent {
    uint32_t page_ids[7];
    uint32_t n_pages;
};

struct FaultEvent {
    uint32_t code;
    uint32_t subject;
};

using HostSignalHandler = void (*)(const HostSignalCell&, cudaStream_t);

struct HostSignalEntry {
    HostSignalHandler fn;
    HostSignalCompletion completion;
    const char* name;
};

extern HostSignalEntry g_host_signal_handlers[MAX_HOST_SIGNAL];

}  // namespace tapid

// The coordination ops carry MULTIPLE __device__ leaf fn pointers, so the registrar captures a
// whole descriptor struct initialized in device context (`_tapid_*_dev_##tag`) and copies it back
// with a single cudaMemcpyFromSymbol — taking each __device__ fn's address individually on the
// host is invalid. The host `_desc_` mirror exists only for the payload-size check.
#define REGISTER_COORD_TRIGGER(tag, condition_id, coord_type_id, fn)                    \
    __device__ CoordTrigger _tapid_ctrigger_dev_##tag{(fn), (coord_type_id)};            \
    static bool _tapid_ctrigger_fetch_##tag(void* out, size_t bytes) {                  \
        return cudaMemcpyFromSymbol(out, _tapid_ctrigger_dev_##tag, bytes) ==            \
               cudaSuccess;                                                            \
    }                                                                                   \
    static const CoordTrigger _tapid_ctrigger_desc_##tag{nullptr, (coord_type_id)};      \
    static ::tapid::Registrar _tapid_ctrigger_reg_##tag{                                \
        ::tapid::Plane::CoordTrigger, (uint16_t)(condition_id),                         \
        &_tapid_ctrigger_desc_##tag, sizeof(CoordTrigger),                              \
        &_tapid_ctrigger_fetch_##tag, #tag}

#define REGISTER_REQUEST_OP(tag, coord_type_id, build_fn, retract_fn, finalize_fn)       \
    __device__ RequestOP _tapid_req_dev_##tag{(build_fn), (retract_fn), (finalize_fn), 0u};\
    static bool _tapid_req_fetch_##tag(void* out, size_t bytes) {                       \
        return cudaMemcpyFromSymbol(out, _tapid_req_dev_##tag, bytes) == cudaSuccess;    \
    }                                                                                   \
    static const RequestOP _tapid_req_desc_##tag{nullptr, nullptr, nullptr, 0u};         \
    static ::tapid::Registrar _tapid_req_reg_##tag{                                     \
        ::tapid::Plane::RequestOp, (uint16_t)(coord_type_id),                           \
        &_tapid_req_desc_##tag, sizeof(RequestOP), &_tapid_req_fetch_##tag, #tag}

#define REGISTER_GRANT_OP(tag, coord_type_id, can_take_fn, claim_fn, transport_fn,       \
                          finalize_fn, drain_fn)                                        \
    __device__ GrantOP _tapid_grant_dev_##tag{                                          \
        (can_take_fn), (claim_fn), (transport_fn), (finalize_fn), (drain_fn)};           \
    static bool _tapid_grant_fetch_##tag(void* out, size_t bytes) {                     \
        return cudaMemcpyFromSymbol(out, _tapid_grant_dev_##tag, bytes) == cudaSuccess;  \
    }                                                                                   \
    static const GrantOP _tapid_grant_desc_##tag{                                       \
        nullptr, nullptr, nullptr, nullptr, nullptr};                                    \
    static ::tapid::Registrar _tapid_grant_reg_##tag{                                   \
        ::tapid::Plane::GrantOp, (uint16_t)(coord_type_id),                             \
        &_tapid_grant_desc_##tag, sizeof(GrantOP), &_tapid_grant_fetch_##tag, #tag}

#define REGISTER_COORD_PROTOCOL(tag, coord_type_id, proto)                              \
    static const CoordProtocol _tapid_coord_proto_##tag = (proto);                      \
    static ::tapid::Registrar _tapid_coord_proto_reg_##tag{                             \
        ::tapid::Plane::CoordProtocol, (uint16_t)(coord_type_id),                       \
        &_tapid_coord_proto_##tag, sizeof(CoordProtocol), nullptr, #tag}

#define REGISTER_HOST_SIGNAL(tag, signal_id, handler_fn, completion_mode)               \
    static const ::tapid::HostSignalEntry _tapid_host_signal_##tag{                     \
        (handler_fn), (completion_mode), #tag};                                         \
    static ::tapid::Registrar _tapid_host_signal_reg_##tag{                             \
        ::tapid::Plane::HostSignal, (uint16_t)(signal_id),                              \
        &_tapid_host_signal_##tag, sizeof(::tapid::HostSignalEntry), nullptr, #tag}

#endif  // TAPID_COORDINATION_CUH
