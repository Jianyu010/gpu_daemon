// src/core/host_side/pyshim.cu — flat C ABI over HostScheduler, for the python pipeline
// scaffold (docs/superpowers/specs/2026-08-11-python-pipeline-scaffold-design.md).
//
// WHY THIS EXISTS
// ---------------
// BindExpertPool takes a raw CUDA device pointer and BORROWS the caller's
// allocation — the ownership model #81 built for vLLM / a user torch script. A
// socket cannot carry a device pointer, so a scaffold that wants to hand real
// weights to TAPID has to be IN the process. This file is that door, kept as
// narrow as possible: opaque handle, no C++ type crosses it, nothing throws.
//
// It is a BOUNDARY, not a second runtime. Every entry forwards to HostScheduler
// and adds only what ctypes cannot express: error strings instead of exceptions,
// and integer status instead of bool/optional.
//
// This is NOT the tapid IPC service (src/core/host_side/ipc_server.cu) and does not replace it.
// A python client that only needs submit/fetch over a socket should use
// python/tapid/client.py against `tapid start`.

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"
#include "core/kv_cache/kv_cache_types.cuh"
#include "core/host_side/host_scheduler.cuh"
#include "tapid/registry.cuh"
#include "tapid/weights.cuh"

namespace {

// Errors are reported through a thread-local string rather than a return-by-
// pointer: ctypes callers read it only after a non-zero status, and threading a
// char** through every entry would double the surface for no gain.
thread_local std::string g_last_error;

void SetError(const char* msg) { g_last_error = msg ? msg : "(no detail)"; }
void ClearError() { g_last_error.clear(); }

// Status codes. Negative is reserved for entries that also return a count.
enum : int {
    TAPID_OK             =  0,
    TAPID_ERR_ARG        = -1,
    TAPID_ERR_STATE      = -2,
    TAPID_ERR_REFUSED    = -3,   // the engine rejected it (set_program, bind)
    TAPID_ERR_TIMEOUT    = -4,
    TAPID_ERR_EXCEPTION  = -5,
};

}  // namespace

// A session owns one HostScheduler. `launched` gates the calls that require the
// persistent megakernel to be resident; `bound_slots` counts successful binds so
// submit can refuse against an unbound pool with a useful message instead of
// letting it surface as a silently wrong answer.
struct TapidSession {
    HostScheduler sched;
    bool          launched{false};
    uint32_t      n_devices{0};
};

// ctypes-safe v1 host binding record. The pointed-to F32 data only has to remain
// alive for tapid_bind_weights_from_host(): the scheduler waits for every H2D
// completion event before returning.
struct TapidDenseWeightSpec {
    uint16_t    layer_idx;
    uint16_t    role;
    uint16_t    shard_id;
    uint16_t    rank;
    uint32_t    dims[4];
    const void* data;
    uint64_t    nbytes;
};

// Append-only v2. Its first 40 bytes are byte-identical to v1; dtype is explicit
// instead of inferred. v1 remains available and means F32 forever.
struct TapidDenseWeightSpecV2 {
    uint16_t    layer_idx;
    uint16_t    role;
    uint16_t    shard_id;
    uint16_t    rank;
    uint32_t    dims[4];
    const void* data;
    uint64_t    nbytes;
    uint16_t    dtype;
    uint16_t    reserved0;
    uint32_t    reserved1;
};

static_assert(sizeof(TapidDenseWeightSpec) == 40u, "DenseWeight v1 ABI changed");
static_assert(sizeof(TapidDenseWeightSpecV2) == 48u, "DenseWeight v2 ABI changed");
static_assert(offsetof(TapidDenseWeightSpecV2, dtype) == sizeof(TapidDenseWeightSpec),
              "DenseWeight v2 must append to the v1 prefix");

inline bool DenseSpecDType(const TapidDenseWeightSpec&, DType& out)
{
    out = DType::F32;
    return true;
}

inline bool DenseSpecDType(const TapidDenseWeightSpecV2& spec, DType& out)
{
    if (spec.reserved0 != 0u || spec.reserved1 != 0u ||
        (spec.dtype != (uint16_t)DType::F32 &&
         spec.dtype != (uint16_t)DType::BF16)) {
        return false;
    }
    out = (DType)spec.dtype;
    return true;
}

template <typename Spec>
int BindWeightsFromHostImpl(TapidSession* s, int logical_id, const Spec* specs,
                            uint32_t n, uint32_t timeout_ms)
{
    if (s == nullptr || specs == nullptr || n == 0u || logical_id < 0 ||
        logical_id >= (int)s->n_devices) {
        SetError("tapid_bind_weights_from_host: invalid session/specs/count/device");
        return TAPID_ERR_ARG;
    }
    std::vector<tapid::HostWeightBinding> tensors(n);
    for (uint32_t i = 0u; i < n; i++) {
        const Spec& in = specs[i];
        DType dtype{};
        if (in.data == nullptr || in.rank == 0u || in.rank > 4u ||
            in.role >= (uint16_t)MAX_DENSE_WEIGHT_ROLES ||
            in.layer_idx >= (uint16_t)MAX_LAYERS || in.shard_id != 0u ||
            !DenseSpecDType(in, dtype)) {
            SetError("tapid_bind_weights_from_host: invalid data/rank/ref/dtype/reserved");
            return TAPID_ERR_ARG;
        }
        tapid::HostWeightBinding& out = tensors[i];
        out.data = in.data;
        out.binding.ref.layer_idx = in.layer_idx;
        out.binding.ref.role = (WeightRole)in.role;
        out.binding.ref.expert_id = WEIGHT_EXPERT_NONE;
        out.binding.ref.shard_id = in.shard_id;
        TensorDesc& td = out.binding.desc;
        td.dtype = dtype;
        td.shape.rank = in.rank;
        td.nbytes = in.nbytes;
        uint64_t stride = 1u;
        for (int d = (int)in.rank - 1; d >= 0; d--) {
            if (in.dims[d] == 0u ||
                stride > std::numeric_limits<uint64_t>::max() / in.dims[d]) {
                SetError("tapid_bind_weights_from_host: empty/overflowing shape");
                return TAPID_ERR_ARG;
            }
            td.shape.dim[d] = in.dims[d];
            td.stride.dim[d] = stride;
            stride *= in.dims[d];
        }
    }
    std::string bind_error;
    const tapid::HostWeightPoolDesc desc{
        tensors.data(), n, 1ull << (uint32_t)logical_id};
    const bool ok = s->sched.BindDenseWeightsFromHost(
        logical_id, desc, std::chrono::milliseconds(timeout_ms), &bind_error);
    if (!ok) {
        SetError(bind_error.c_str());
        return TAPID_ERR_REFUSED;
    }
    ClearError();
    return TAPID_OK;
}

extern "C" {

const char* tapid_last_error(void)
{
    return g_last_error.empty() ? "" : g_last_error.c_str();
}

// ---------------------------------------------------------------------------
// ABI introspection. Pure constants — touches no CUDA, so python can validate
// its ctypes mirror at import time on a machine with no GPU, and a config.cuh
// change fails loudly instead of quietly corrupting a SetProgram payload.
// Index order is mirrored by python/tapid/bench/abi.py. This table exports only
// core ABI/config values; model vocabulary belongs to model-side Python data.
// ---------------------------------------------------------------------------
int tapid_abi_sizes(uint32_t* out, size_t n)
{
    static const uint32_t kValues[] = {
        (uint32_t)sizeof(Step),                 // 0
        (uint32_t)sizeof(ProgramSection),       // 1
        (uint32_t)sizeof(SetProgramPayload),    // 2
        (uint32_t)MAX_PROGRAM_SECTIONS,         // 3
        (uint32_t)MAX_SECTION_STEPS,            // 4
        (uint32_t)MAX_PROGRAM_STEPS,            // 5
        (uint32_t)MAX_DEVICES,                  // 6
        (uint32_t)N_TOKEN_BUFFER,               // 7
        (uint32_t)EXPERT_DIM_0,                 // 8
        (uint32_t)MAX_PIPELINE_STAGES,          // 9
        (uint32_t)N_WORK_SLABS,                 // 10
        (uint32_t)MAX_BLOCK_CLASS,              // 11
        (uint32_t)STEP_FLAG_TERMINAL,           // 12
        (uint32_t)STEP_FLAG_TERMINAL_META,      // 13
        (uint32_t)INVALID_PC,                   // 14
        (uint32_t)N_LOCAL_EXPERT_PER_DEVICE,    // 15
        (uint32_t)TOTAL_NUM_EXPERT,             // 16
        (uint32_t)EXPERT_DIM_1,                 // 17
        (uint32_t)sizeof(TapidDenseWeightSpec), // 18
        (uint32_t)sizeof(TapidDenseWeightSpecV2),// 19
        (uint32_t)N_RECV_RING_DEPTH,             // 20
        (uint32_t)MAX_WORK_SLABS_CAP,            // 21
        (uint32_t)MAX_RECV_RING_DEPTH_CAP,       // 22
        (uint32_t)sizeof(tapid::ps::ParallelPlan), // 23
        (uint32_t)sizeof(TokenId),               // 24 (issue #190 decode drain)
        (uint32_t)N_TERMINAL,                    // 25 == MAX_DECODE_SLOTS
    };
    const int count = (int)(sizeof(kValues) / sizeof(kValues[0]));
    if (out == nullptr) return count;          // query the count with a null buffer
    const size_t copy = (n < (size_t)count) ? n : (size_t)count;
    std::memcpy(out, kValues, copy * sizeof(uint32_t));
    return count;
}

// Every registration in this binary, one "plane\tid\tname\n" line per entry.
// Reads the process-wide list filled by the REGISTER_* Registrar constructors at
// STATIC INIT, so it needs neither a GPU nor InitRegistries(). This is what lets
// a python case name a SOP by string instead of hardcoding a BlockClass number.
//
// Returns the number of bytes the full listing needs (excluding the terminator),
// so a caller that under-sized its buffer can size it exactly and retry.
int tapid_registry_list(char* buf, size_t cap)
{
    try {
        static const char* kPlane[] = {"Sop", "WorkerOp", "CoordTrigger", "RequestOp",
                                       "GrantOp", "CoordProtocol", "HostSignal",
                                       "SopTiling"};
        const tapid::RegistrationList& list = tapid::RegistryList();
        std::string s;
        for (uint32_t i = 0; i < list.n; i++) {
            const tapid::Registration& r = list.items[i];
            const uint8_t p = (uint8_t)r.plane;
            s += (p < (uint8_t)(sizeof(kPlane) / sizeof(kPlane[0]))) ? kPlane[p] : "Unknown";
            s += '\t';
            s += std::to_string((unsigned)r.id);
            s += '\t';
            s += (r.name ? r.name : "(unnamed)");
            s += '\n';
        }
        if (buf != nullptr && cap > 0) {
            const size_t copy = (s.size() < cap - 1) ? s.size() : cap - 1;
            std::memcpy(buf, s.data(), copy);
            buf[copy] = '\0';
        }
        ClearError();
        return (int)s.size();
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

// gpu_ids: n physical device indices, 1..MAX_DEVICES. synthetic_experts stands
// up a SyntheticExpertPool per device (constant float(expert_id)) bound through
// the same door — pass 0 when the caller will bind real torch tensors.
TapidSession* tapid_open_with_pools(const int* gpu_ids, uint32_t n, int synthetic_experts,
                                    uint32_t work_slabs, uint32_t recv_ring_depth)
{
    try {
        if (gpu_ids == nullptr || n == 0 || n > (uint32_t)MAX_DEVICES) {
            SetError("tapid_open: n must be 1..MAX_DEVICES and gpu_ids non-null");
            return nullptr;
        }
        TapidSession* s = new TapidSession();
        if (!s->sched.Initialize(gpu_ids, n, synthetic_experts != 0,
                                 work_slabs, recv_ring_depth)) {
            delete s;
            SetError("HostScheduler::Initialize failed — a duplicate SOP id, an invalid "
                     "descriptor, an unusable device id, or launch pools out of range; "
                     "the registrar printed which");
            return nullptr;
        }
        s->n_devices = n;
        ClearError();
        return s;
    } catch (const std::exception& e) {
        SetError(e.what());
        return nullptr;
    }
}

TapidSession* tapid_open(const int* gpu_ids, uint32_t n, int synthetic_experts)
{
    return tapid_open_with_pools(gpu_ids, n, synthetic_experts,
                                 (uint32_t)N_WORK_SLABS, (uint32_t)N_RECV_RING_DEPTH);
}

int tapid_launch(TapidSession* s)
{
    try {
        if (s == nullptr) { SetError("tapid_launch: null session"); return TAPID_ERR_ARG; }
        if (s->launched)  { ClearError(); return TAPID_OK; }   // idempotent
        s->sched.LaunchAll();
        s->launched = true;
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

void tapid_close(TapidSession* s)
{
    if (s == nullptr) return;
    try {
        if (s->launched) s->sched.Shutdown();
    } catch (...) {
        // Destructor path: a throw here would cross the C boundary into ctypes,
        // which has no way to handle it. Losing the message beats terminating.
    }
    delete s;
}

int tapid_active_device_count(TapidSession* s)
{
    if (s == nullptr) { SetError("tapid_active_device_count: null session"); return TAPID_ERR_ARG; }
    return (int)s->sched.active_device_count();
}

// ---------------------------------------------------------------------------
// Weights — the caller owns the allocation and must keep it alive
// ---------------------------------------------------------------------------

// base is a DEVICE pointer in this process's context (torch: tensor.data_ptr()).
// offsets_elems are ELEMENTS, not bytes — the unit ExpertMapLocal.offsets[] uses.
// The caller keeps ownership; take_ownership is deliberately not exposed, because
// a python caller handing over a torch allocation for cudaFree is a double-free
// waiting to happen.
int tapid_bind_expert_pool(TapidSession* s, int logical_id, void* base,
                           const uint32_t* ids, const uint32_t* offsets_elems,
                           uint32_t n, uint32_t dtype, uint32_t timeout_ms)
{
    try {
        if (s == nullptr) { SetError("tapid_bind_expert_pool: null session"); return TAPID_ERR_ARG; }
        if (base == nullptr || ids == nullptr || offsets_elems == nullptr || n == 0) {
            SetError("tapid_bind_expert_pool: null base/ids/offsets or n == 0");
            return TAPID_ERR_ARG;
        }
        if (dtype > (uint32_t)DType::U8) {
            SetError("tapid_bind_expert_pool: dtype code out of range");
            return TAPID_ERR_ARG;
        }
        const bool ok = s->sched.BindExpertPool(logical_id, base, ids, offsets_elems, n,
                                                (DType)dtype, /*take_ownership=*/false,
                                                std::chrono::milliseconds(timeout_ms));
        if (!ok) {
            SetError("BindExpertPool refused: bad logical id, an expert id >= MAX_EXPERT_ID, "
                     "or admission did not drain within the timeout — nothing was bound");
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int tapid_expert_pool_bound(TapidSession* s)
{
    if (s == nullptr) { SetError("tapid_expert_pool_bound: null session"); return TAPID_ERR_ARG; }
    return s->sched.IsExpertPoolBound() ? 1 : 0;
}

// Explicit host-resident convenience matching PR #100. It allocates an owned
// device arena and publishes a complete per-device DenseWeight table; callers
// with an existing CUDA allocation should continue to use the borrowed door.
int tapid_bind_weights_from_host(TapidSession* s, int logical_id,
                                 const TapidDenseWeightSpec* specs,
                                 uint32_t n, uint32_t timeout_ms)
{
    try {
        return BindWeightsFromHostImpl(s, logical_id, specs, n, timeout_ms);
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int tapid_bind_weights_from_host_v2(TapidSession* s, int logical_id,
                                    const TapidDenseWeightSpecV2* specs,
                                    uint32_t n, uint32_t timeout_ms)
{
    try {
        return BindWeightsFromHostImpl(s, logical_id, specs, n, timeout_ms);
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// ---------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------

// payload is a byte-identical SetProgramPayload built by the caller (python packs
// it from the same field layout; tapid_abi_sizes pins the sizes). Passing bytes
// rather than a struct keeps the ABI in exactly one place on each side.
int tapid_set_program(TapidSession* s, const void* payload, size_t nbytes,
                      uint32_t timeout_ms)
{
    try {
        if (s == nullptr || payload == nullptr) {
            SetError("tapid_set_program: null session or payload");
            return TAPID_ERR_ARG;
        }
        constexpr size_t kLegacySetProgramBytes =
            8u + 3u * sizeof(ProgramSection);
        if (nbytes != sizeof(SetProgramPayload) &&
            nbytes != kLegacySetProgramBytes) {
            SetError("tapid_set_program: payload size is neither current nor legacy "
                     "SetProgramPayload ABI — check tapid_abi_sizes");
            return TAPID_ERR_ARG;
        }
        SetProgramPayload p{};
        std::memcpy(&p, payload, nbytes);
        if (nbytes == kLegacySetProgramBytes && p.n_sections > 3u) {
            SetError("tapid_set_program: legacy payload cannot contain more than 3 sections");
            return TAPID_ERR_ARG;
        }
        const HostCommandResult r =
            s->sched.set_program(p, std::chrono::milliseconds(timeout_ms));
        if (r != HostCommandResult::Ok) {
            SetError("set_program rejected the program — is every node kind REGISTER_SOP'd "
                     "in this binary, and does its declared demand fit work_slabs?");
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Issue #187: install a program AND its load-time parallel plan in one host
// round-trip. plan is a 16-byte tapid::ps::ParallelPlan (packed). Passing an
// all-zero plan is the single-card default (NormalizePlan on the host side).
int tapid_load_program(TapidSession* s, const void* payload, size_t nbytes,
                       const void* plan, uint32_t timeout_ms)
{
    try {
        if (s == nullptr || payload == nullptr) {
            SetError("tapid_load_program: null session or payload");
            return TAPID_ERR_ARG;
        }
        if (nbytes != sizeof(SetProgramPayload)) {
            SetError("tapid_load_program: payload size is not the current "
                     "SetProgramPayload ABI — check tapid_abi_sizes");
            return TAPID_ERR_ARG;
        }
        SetProgramPayload p{};
        std::memcpy(&p, payload, nbytes);

        tapid::ps::ParallelPlan pl{};
        if (plan != nullptr) std::memcpy(&pl, plan, sizeof(pl));

        const HostCommandResult r =
            s->sched.set_program(p, std::chrono::milliseconds(timeout_ms), pl);
        if (r != HostCommandResult::Ok) {
            SetError("load_program rejected — program invalid for the plan, or the "
                     "plan's launch pools are too small (see stderr)");
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// ---------------------------------------------------------------------------
// Data plane
// ---------------------------------------------------------------------------

int tapid_submit(TapidSession* s, uint64_t request_id, const float* data, size_t n,
                 uint32_t n_rows, uint32_t n_cols, uint32_t expert_hint)
{
    try {
        if (s == nullptr || data == nullptr) {
            SetError("tapid_submit: null session or data");
            return TAPID_ERR_ARG;
        }
        if (!s->launched) {
            SetError("tapid_submit: call tapid_launch() first — the persistent kernel "
                     "is not resident, so nothing would ever drain this batch");
            return TAPID_ERR_STATE;
        }
        if (!s->sched.HasExecutionPlan()) {
            SetError("tapid_submit: no execution plan installed — call tapid_set_program() "
                     "before submitting; nothing was queued");
            return TAPID_ERR_STATE;
        }
        for (uint32_t logical_id = 0u; logical_id < s->n_devices; logical_id++) {
            if (!s->sched.IsWeightBound((int)logical_id)) {
                SetError("tapid_submit: a logical device has neither DenseWeight nor "
                         "ExpertPool bound; bind the program's weight source before submit");
                return TAPID_ERR_STATE;
            }
        }
        if (expert_hint >= (uint32_t)MAX_EXPERT_ID) {
            SetError("tapid_submit: expert_hint must be less than MAX_EXPERT_ID");
            return TAPID_ERR_ARG;
        }
        const TensorShapeStatus shape =
            s->sched.SubmitToken(request_id, data, n, n_rows, n_cols, expert_hint);
        if (shape == TensorShapeStatus::NoExecutionPlan) {
            SetError("tapid_submit: no execution plan installed — call tapid_set_program() "
                     "before submitting; nothing was queued");
            return TAPID_ERR_STATE;
        }
        if (shape != TensorShapeStatus::Ok) {
            SetError("tapid_submit: invalid runtime tensor shape");
            return TAPID_ERR_ARG;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int tapid_submit_v2(TapidSession* s, uint64_t request_id, const void* data, size_t n,
                    uint16_t dtype, uint32_t n_rows, uint32_t n_cols,
                    uint32_t expert_hint)
{
    if (dtype == (uint16_t)DType::F32) {
        return tapid_submit(s, request_id, static_cast<const float*>(data), n,
                            n_rows, n_cols, expert_hint);
    }
    try {
        if (s == nullptr || data == nullptr || dtype != (uint16_t)DType::BF16) {
            SetError("tapid_submit_v2: invalid session/data or unsupported dtype");
            return TAPID_ERR_ARG;
        }
        if (!s->launched) {
            SetError("tapid_submit_v2: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        if (!s->sched.HasExecutionPlan()) {
            SetError("tapid_submit_v2: no execution plan installed — call tapid_set_program() "
                     "before submitting; nothing was queued");
            return TAPID_ERR_STATE;
        }
        for (uint32_t logical_id = 0u; logical_id < s->n_devices; logical_id++) {
            if (!s->sched.IsWeightBound((int)logical_id)) {
                SetError("tapid_submit_v2: a logical device has no bound weight source");
                return TAPID_ERR_STATE;
            }
        }
        if (expert_hint >= (uint32_t)MAX_EXPERT_ID) {
            SetError("tapid_submit_v2: expert_hint must be less than MAX_EXPERT_ID");
            return TAPID_ERR_ARG;
        }
        const TensorShapeStatus shape = s->sched.SubmitTokenTyped(
            request_id, data, n, (DType)dtype, n_rows, n_cols, expert_hint);
        if (shape == TensorShapeStatus::NoExecutionPlan) {
            SetError("tapid_submit_v2: no execution plan installed — call tapid_set_program() "
                     "before submitting; nothing was queued");
            return TAPID_ERR_STATE;
        }
        if (shape != TensorShapeStatus::Ok) {
            SetError("tapid_submit_v2: invalid runtime tensor shape");
            return TAPID_ERR_ARG;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Returns the number of elements the result HOLDS (which may exceed cap; the copy
// is truncated to cap and the caller can resize and refetch only if it has not
// consumed the one-shot entry — so callers should size from tapid_abi_sizes up
// front). 0 with TAPID_ERR_TIMEOUT in the error string means the fetch timed out.
int64_t tapid_fetch(TapidSession* s, uint64_t request_id, uint32_t timeout_ms,
                    float* out, size_t cap,
                    uint32_t* out_rows, uint32_t* out_cols)
{
    try {
        if (s == nullptr || out == nullptr || out_rows == nullptr || out_cols == nullptr) {
            SetError("tapid_fetch: null session, output buffer, or shape pointer");
            return TAPID_ERR_ARG;
        }
        TensorResult r =
            s->sched.FetchResult(request_id, std::chrono::milliseconds(timeout_ms));
        if (!r.ok) {
            SetError("fetch timed out with no result. For a SOP this usually means a "
                     "dependency edge that never clears: a stage dep too weak to gate the "
                     "next stage leaves the WaitList holding tiles forever");
            return TAPID_ERR_TIMEOUT;
        }
        const size_t copy = (r.payload.size() < cap) ? r.payload.size() : cap;
        std::memcpy(out, r.payload.data(), copy * sizeof(float));
        *out_rows = r.rows;
        *out_cols = r.cols;
        ClearError();
        return (int64_t)r.payload.size();
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Decode drain (issue #190): fetch ALL queued results for request_id in one
// call — a decode sequence appends one [1, cols] result per step and this is
// the door that picks up every token produced since the last drain. Payload
// rows arrive concatenated (rows = sum of per-entry rows); out_tokens receives
// the TokenId sidecars (16 B each, see buffer_types.cuh) in the same order.
// Returns the number of payload elements the result HOLDS (may exceed cap; the
// copy is truncated), or negative on error/timeout. token_cap is in ELEMENTS
// (TokenId count); a 0/null token buffer skips the sidecar copy.
int64_t tapid_fetch_with_token_ids(TapidSession* s, uint64_t request_id,
                                   uint32_t timeout_ms,
                                   float* out, size_t cap,
                                   uint32_t* out_rows, uint32_t* out_cols,
                                   TokenId* out_tokens, size_t token_cap)
{
    try {
        if (s == nullptr || out == nullptr || out_rows == nullptr ||
            out_cols == nullptr) {
            SetError("tapid_fetch_with_token_ids: null session, output buffer, "
                     "or shape pointer");
            return TAPID_ERR_ARG;
        }
        std::vector<float> payload;
        std::vector<TokenId> tokens;
        uint32_t rows = 0u, cols = 0u;
        const bool ok = s->sched.FetchResultWithTokenIds(
            request_id, payload, tokens, rows, cols,
            std::chrono::milliseconds(timeout_ms));
        if (!ok) {
            SetError("fetch_with_token_ids timed out with nothing queued. For a "
                     "decode slot this usually means the daemon stopped (EOS or "
                     "budget) and the final drain already happened");
            return TAPID_ERR_TIMEOUT;
        }
        const size_t copy = (payload.size() < cap) ? payload.size() : cap;
        std::memcpy(out, payload.data(), copy * sizeof(float));
        if (out_tokens != nullptr && token_cap > 0u) {
            const size_t tcopy =
                (tokens.size() < token_cap) ? tokens.size() : token_cap;
            std::memcpy(out_tokens, tokens.data(), tcopy * sizeof(TokenId));
        }
        *out_rows = rows;
        *out_cols = cols;
        ClearError();
        return (int64_t)payload.size();
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// ---------------------------------------------------------------------------
// kv_cache_mgr (issue #190 decode design §3.1) — per-device manager control.
// Configure fans out to every active device and republishes the descriptor +
// decode-ctl tables under the same admission quiesce as a DenseWeight bind.
// ---------------------------------------------------------------------------

// Review 1.3: the embed_layer/embed_role/hidden params are gone — the daemon
// feeds token ids only and the model's entry Embed SOP resolves the vocabulary
// binding itself, so core no longer carries the embed key.
int tapid_kv_configure(TapidSession* s, uint32_t max_slots, uint32_t max_len,
                       const uint32_t* layer_kinds, uint32_t n_layers,
                       uint32_t paged_stride_elems, uint64_t fixed_state_elems,
                       uint32_t paged_dtype, uint32_t fixed_dtype,
                       uint32_t eos_id, uint32_t timeout_ms)
{
    try {
        if (s == nullptr || layer_kinds == nullptr || n_layers == 0u) {
            SetError("tapid_kv_configure: null session/layer_kinds or n_layers == 0");
            return TAPID_ERR_ARG;
        }
        if (!s->launched) {
            SetError("tapid_kv_configure: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        if (paged_dtype != (uint32_t)DType::BF16 && paged_dtype != (uint32_t)DType::F32) {
            SetError("tapid_kv_configure: paged_dtype must be BF16 or F32");
            return TAPID_ERR_ARG;
        }
        if (fixed_dtype != (uint32_t)DType::BF16 && fixed_dtype != (uint32_t)DType::F32) {
            SetError("tapid_kv_configure: fixed_dtype must be BF16 or F32");
            return TAPID_ERR_ARG;
        }
        tapid::DecodeLoopCtl ctl{};
        ctl.eos_id     = eos_id;
        std::string error;
        const bool ok = s->sched.KvConfigure(
            max_slots, max_len, layer_kinds, n_layers, paged_stride_elems,
            fixed_state_elems, (DType)paged_dtype, (DType)fixed_dtype, ctl,
            std::chrono::milliseconds(timeout_ms), &error);
        if (!ok) {
            SetError(("tapid_kv_configure refused: " + error).c_str());
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int tapid_kv_alloc(TapidSession* s, uint32_t slot, uint32_t prompt_len,
                   uint32_t max_new_tokens)
{
    try {
        if (s == nullptr) { SetError("tapid_kv_alloc: null session"); return TAPID_ERR_ARG; }
        if (!s->launched) {
            SetError("tapid_kv_alloc: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        std::string error;
        if (!s->sched.KvAllocSequence(slot, prompt_len, max_new_tokens, &error)) {
            SetError(("tapid_kv_alloc refused: " + error).c_str());
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int tapid_kv_release(TapidSession* s, uint32_t slot)
{
    try {
        if (s == nullptr) { SetError("tapid_kv_release: null session"); return TAPID_ERR_ARG; }
        if (!s->launched) {
            SetError("tapid_kv_release: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        std::string error;
        if (!s->sched.KvReleaseSequence(slot, &error)) {
            SetError(("tapid_kv_release refused: " + error).c_str());
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// External page-table filler (paged KV): replace a slot's page row with
// caller-supplied page ids. This is the seam that lets vLLM's KVCacheManager
// own the page-allocation decisions while the device contract stays TAPID's
// own table — decode_smoke never calls this and keeps the built-in allocator.
int tapid_kv_set_pages(TapidSession* s, uint32_t slot, const uint32_t* page_ids,
                       uint32_t n_pages)
{
    try {
        if (s == nullptr) { SetError("tapid_kv_set_pages: null session"); return TAPID_ERR_ARG; }
        if (!s->launched) {
            SetError("tapid_kv_set_pages: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        std::string error;
        if (!s->sched.KvSetPages(slot, page_ids, n_pages, &error)) {
            SetError(("tapid_kv_set_pages refused: " + error).c_str());
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// External filler mode (vLLM): the built-in page allocator stands down —
// kv_alloc stops popping/zeroing/tracking internal pages and kv_set_pages
// owns each slot's page row end to end. decode_smoke never calls this and
// keeps the built-in allocator.
int tapid_kv_set_filler(TapidSession* s, uint32_t filler)
{
    try {
        if (s == nullptr) { SetError("tapid_kv_set_filler: null session"); return TAPID_ERR_ARG; }
        if (!s->launched) {
            SetError("tapid_kv_set_filler: call tapid_launch() first");
            return TAPID_ERR_STATE;
        }
        s->sched.KvSetFiller(filler != 0u);
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Returns the bytes the full audit listing needs (excluding the terminator), so
// an under-sized caller can size exactly and retry. Meta-only: descriptor
// table state (len/cap/in_use/gen per (slot, layer)), no content checksum.
int64_t tapid_kv_audit(TapidSession* s, char* buf, size_t cap)
{
    try {
        if (s == nullptr) { SetError("tapid_kv_audit: null session"); return TAPID_ERR_ARG; }
        std::string out;
        if (!s->sched.KvDumpAudit(out)) {
            SetError("tapid_kv_audit: one or more devices failed the dump");
        }
        if (buf != nullptr && cap > 0u) {
            const size_t copy = (out.size() < cap - 1) ? out.size() : cap - 1;
            std::memcpy(buf, out.data(), copy);
            buf[copy] = '\0';
        }
        ClearError();
        return (int64_t)out.size();
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Issue #122 latency probe: device-side trace ring I/O. The ring exists only in
// TAPID_TEST_PIPELINE_TRACE builds (which tapid-pyshim is). Reads are
// non-blocking snapshots of whatever the device has appended so far.
// ReadAgentTrace caps the copy at min(ring_idx, N_TRACE, max_n) so a caller
// passing a smaller buffer still gets a clean prefix.

int tapid_reset_trace(TapidSession* s, int logical_id)
{
    try {
        if (s == nullptr) { SetError("tapid_reset_trace: null session"); return TAPID_ERR_ARG; }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices) {
            SetError("tapid_reset_trace: logical_id out of range");
            return TAPID_ERR_ARG;
        }
        s->sched.ResetAgentTrace(logical_id);
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Returns the number of IssueTraceRecord entries copied into out (<= max_n);
// negative on error. Each record carries clock_ns from the device-global
// %globaltimer, so events from the JobIssuer CTA and the SBW CTA are directly
// comparable.
int64_t tapid_read_trace(TapidSession* s, int logical_id,
                         IssueTraceRecord* out, uint32_t max_n)
{
    try {
        if (s == nullptr || out == nullptr) {
            SetError("tapid_read_trace: null session or out buffer");
            return TAPID_ERR_ARG;
        }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices) {
            SetError("tapid_read_trace: logical_id out of range");
            return TAPID_ERR_ARG;
        }
        uint32_t got = s->sched.ReadAgentTrace(logical_id, out, max_n);
        ClearError();
        return (int64_t)got;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Hang snapshot: print one device's live scheduling state to stdout. For a fetch that
// timed out -- call it twice a few seconds apart; what did not move is the stall.
int tapid_debug_dump(TapidSession* s, int logical_id)
{
    try {
        if (s == nullptr) { SetError("tapid_debug_dump: null session"); return TAPID_ERR_ARG; }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices) {
            SetError("tapid_debug_dump: logical_id out of range");
            return TAPID_ERR_ARG;
        }
        s->sched.DebugDumpAgent(logical_id);
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// ---------------------------------------------------------------------------
// Runtime config
// ---------------------------------------------------------------------------
// UPDATE_CONFIG over the pyshim. The socket DaemonClient has had this since
// Step 6, but a bench that owns the weights has to be in-process, and reloading
// 45 GiB per A/B arm both dominates the run time and injects the largest source
// of wall-clock variance. Fanning one UPDATE_CONFIG at every active device lets
// one loaded process sweep an arm set.
//
// The setter takes the ConfigField as a raw uint32 rather than the enum: ctypes
// has no enum, and the device-side ApplyUpdateConfig already rejects an unknown
// field with InvalidPayload. Validating the range twice would only add a second
// place to forget a new field.
int tapid_update_config(TapidSession* s, uint32_t field, uint32_t value,
                        uint32_t timeout_ms)
{
    try {
        if (s == nullptr) {
            SetError("tapid_update_config: null session");
            return TAPID_ERR_ARG;
        }
        if (!s->launched) {
            SetError("tapid_update_config: launch() first — UPDATE_CONFIG is a host "
                     "command and needs the persistent kernel resident");
            return TAPID_ERR_STATE;
        }
        const HostCommandResult r = s->sched.update_config(
            (ConfigField)field, value, std::chrono::milliseconds(timeout_ms));
        if (r == HostCommandResult::InvalidPayload) {
            SetError("tapid_update_config: the device rejected the field/value pair "
                     "— check ConfigField and the per-field guards in "
                     "ApplyUpdateConfig (src/core/device_side/daemon/coordinate_daemons.cu)");
            return TAPID_ERR_REFUSED;
        }
        if (r == HostCommandResult::Timeout) {
            SetError("tapid_update_config: timed out waiting for a device ack");
            return TAPID_ERR_TIMEOUT;
        }
        if (r != HostCommandResult::Ok) {
            SetError("tapid_update_config: device returned a non-Ok result");
            return TAPID_ERR_REFUSED;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

// Read back one RuntimeConfig field from one device's live config. update_config
// fans out best-effort and can succeed on some devices and not others, so an
// experiment that trusts the knob has to read it back per device rather than
// trust the aggregate status. Same field ids as the setter.
int tapid_read_config(TapidSession* s, int logical_id, uint32_t field,
                      uint32_t* out)
{
    try {
        if (s == nullptr || out == nullptr) {
            SetError("tapid_read_config: null session or out pointer");
            return TAPID_ERR_ARG;
        }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices) {
            SetError("tapid_read_config: logical_id out of range");
            return TAPID_ERR_ARG;
        }
        const RuntimeConfig rc = s->sched.ReadAgentRtCfg(logical_id);
        switch ((ConfigField)field) {
            case ConfigField::HotspotSbThreshold:
                *out = rc.hotspot_sb_threshold; break;
            case ConfigField::NanosleepPollDelayNs:
                *out = rc.nanosleep_poll_delay_ns; break;
            case ConfigField::NanosleepSlotWaitNs:
                *out = rc.nanosleep_slot_wait_ns; break;
            case ConfigField::NanosleepPollMaxNs:
                *out = rc.nanosleep_poll_max_ns; break;
            case ConfigField::ProviderIdleRetractIters:
                *out = rc.provider_idle_retract_iters; break;
            case ConfigField::OmniRetryLimit:
                *out = rc.omni_retry_limit; break;
            case ConfigField::SchedMode:
                *out = (uint32_t)rc.sched_mode; break;
            case ConfigField::CoordDaemonPassMaxSteps:
                *out = rc.coord_daemon_pass_max_steps; break;
            case ConfigField::CoordGrantAuditBudget:
                *out = rc.coord_grant_audit_budget; break;
            case ConfigField::CoordRequestAuditBudget:
                *out = rc.coord_request_audit_budget; break;
            case ConfigField::ExpertShareActiveBalance:
                *out = rc.expert_share_active_balance; break;
            default:
                SetError("tapid_read_config: unknown ConfigField");
                return TAPID_ERR_ARG;
        }
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

#ifdef TAPID_TEST_CORE_PROFILE
uint64_t tapid_core_profile_size()
{
    return sizeof(CoreProfile);
}

int tapid_core_profile_layout(uint32_t* out, size_t n)
{
    static const uint32_t kValues[] = {
        CORE_PROFILE_SCHEMA_VERSION,
        (uint32_t)N_WORKERS_PER_DEVICE,
        CORE_PROFILE_FUNC_CAPACITY,
        CORE_PROFILE_EVENT_CAPACITY,
        CORE_PROFILE_SCOREBOARD_MAP_CAPACITY,
        (uint32_t)MAX_JOBS_PER_STAGE,
        (uint32_t)MAX_COMPLETION_ROW_GROUPS,
        (uint32_t)MAX_COMPLETION_COL_GROUPS,
    };
    const int count = (int)(sizeof(kValues) / sizeof(kValues[0]));
    if (out == nullptr) return count;
    const size_t copy = (n < (size_t)count) ? n : (size_t)count;
    std::memcpy(out, kValues, copy * sizeof(uint32_t));
    return count;
}

int tapid_reset_core_profile(TapidSession* s, int logical_id, uint32_t mode)
{
    try {
        if (s == nullptr) {
            SetError("tapid_reset_core_profile: null session");
            return TAPID_ERR_ARG;
        }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices ||
            mode > (uint32_t)CoreProfileMode::SampledEvents) {
            SetError("tapid_reset_core_profile: invalid device or mode");
            return TAPID_ERR_ARG;
        }
        s->sched.ResetAgentCoreProfile(logical_id, (CoreProfileMode)mode);
        ClearError();
        return TAPID_OK;
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}

int64_t tapid_read_core_profile(TapidSession* s, int logical_id,
                                void* out, uint64_t cap)
{
    try {
        if (s == nullptr || out == nullptr || cap < sizeof(CoreProfile)) {
            SetError("tapid_read_core_profile: null session/output or undersized buffer");
            return TAPID_ERR_ARG;
        }
        if (logical_id < 0 || (uint32_t)logical_id >= s->n_devices) {
            SetError("tapid_read_core_profile: logical_id out of range");
            return TAPID_ERR_ARG;
        }
        auto snapshot = std::make_unique<CoreProfile>();
        s->sched.ReadAgentCoreProfile(logical_id, *snapshot);
        std::memcpy(out, snapshot.get(), sizeof(CoreProfile));
        ClearError();
        return (int64_t)sizeof(CoreProfile);
    } catch (const std::exception& e) {
        SetError(e.what());
        return TAPID_ERR_EXCEPTION;
    }
}
#endif

}  // extern "C"
