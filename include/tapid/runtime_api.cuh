#ifndef TAPID_RUNTIME_API_CUH
#define TAPID_RUNTIME_API_CUH

// ====================================================================
// tapid/runtime_api.cuh — public runtime facade (Step 6 §3 / D6.7-D6.13).
//
// TapidRuntime is the runtime-facing control surface for a compiled TAPID
// instance. It loads a model (deriving its Pipeline program in the same call
// via registered layer-shape templates), arms coordination policies, tunes
// live runtime fields, moves data through terminal pools, and introspects the
// running binary. There is NO standalone set_program method (D6.7, decided
// 2026-07-01): Pipeline construction is an internal mechanism load_model and
// layer-shape templates use, not a public per-model entry point.
//
// Boundary: this header is PUBLIC. It forward-declares HostScheduler (the
// existing host wrapper, IMPLEMENT §4 "add methods there first instead of
// inventing a parallel runtime object") and does NOT include host_scheduler.cuh
// or any other private core header. The implementation TU
// (src/core/host_side/tapid_runtime.cu)
// includes host_scheduler.cuh privately, exactly like src/core/apps/tapid_main.cu already
// does. A developer TU including only this header stays off private core.
//
// The API set (DESIGN_step6 §3):
//   load_model(manifest)                         — derives + installs the program
//   enable_coord / disable_coord / update_coord_params
//   update_config(field, value)
//   dump_config()                                — read-only introspection (D6.13)
//   feed(input_batch) / gather(output_handle)
// ====================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"        // shared ABI: HostCommandResult, ConfigField, payloads, RuntimeConfig, TokenId, Step, BlockClass
#include "tapid/layer_shape.cuh"   // LayerShapeId, Placement, BoundaryBudget
#include "tapid/weights.cuh"

class HostScheduler;   // forward-declaration — defined in host_scheduler.cuh (private core)

namespace tapid {

// ---- Model loading -------------------------------------------------------

// One layer-shape reference in a manifest: which topology template, how many
// repeats (layer count), and the topology-specific parameter blob. A model
// that differs only in count/params is a new manifest, zero new code (D6.8).
struct LayerShapeRef {
    LayerShapeId shape;
    uint32_t     count;        // number of repeated layer bodies of this shape
    const void*  params;       // topology-specific param struct (const void*; like registrar payload)
};

// ModelManifest is the program-topology input to load_model. Adapter metadata
// remains reserved/unused; weights enter independently through bind_weights.
struct ModelManifest {
    const char*     checkpoint;       // reserved adapter metadata; core does not read it
    const char*     tensor_map;       // reserved adapter metadata; core does not read it
    LayerShapeRef*  layer_shapes;     // array of n_layer_shapes entries
    uint32_t        n_layer_shapes;
    Placement       placement;
    BlockClass      terminal_kind;    // terminal step's node_kind (load_model appends the tail)
};

struct ModelHandle {
    uint64_t id;       // 0 = invalid / no model loaded
    bool     valid;
};

// ---- Feed / gather -------------------------------------------------------

// RequestHandle — correlation key returned by feed, consumed by gather.
struct RequestHandle {
    uint64_t request_id;
    bool     valid;
};

// InputBatch — explicit runtime-active rectangle. Compile-time DataBlock
// dimensions remain allocation caps and are never substituted for zero extents.
struct InputBatch {
    const float* data;
    size_t       n_elements;
    uint32_t     rows;
    uint32_t     cols;
    uint32_t     expert_hint;
};

// OutputBatch — gather result. ok=false on timeout. payload + token-id sidecar
// are the two-witness fetch (DESIGN_step4p5 §2.8 / issue #29).
struct OutputBatch {
    bool                 ok;
    std::vector<float>   payload;
    std::vector<TokenId> token_ids;
    uint32_t             rows;
    uint32_t             cols;
};

// ---- Introspection (D6.13) ----------------------------------------------

struct RegisteredVocabItem {
    const char* plane;   // "Sop"/"WorkerOp"/"CoordTrigger"/"RequestOp"/"GrantOp"/"CoordProtocol"/"HostSignal"/"LayerShape"
    uint16_t    id;
    const char* name;
};

struct EnabledCoordSnapshotItem {
    uint16_t      slot;
    bool          configured;      // generation-bearing slot; false means never accepted
    bool          enabled;
    ConditionType condition;
    CoordType     raises;
    uint8_t       urgency_layer;
    uint16_t      param_slot;
    uint32_t      generation;
};

struct TapidConfigDump {
    // compile-time caps (from config.cuh)
    size_t max_block_class;
    size_t max_program_steps;
    size_t max_program_sections;
    size_t max_section_steps;
    size_t max_coord_type;
    size_t max_enabled_coords;
    size_t coord_urgency_levels;
    size_t coord_user_words;
    size_t host_signal_payload_words;
    // Issue #63: compiled capacity vs launch-time realized topology, reported
    // separately. logical_to_physical_gpu covers the active prefix only;
    // inactive capacity is NOT deployed hardware.
    size_t max_devices;
    uint32_t active_device_count;
    std::vector<int> logical_to_physical_gpu;

    // registered vocabulary (from tapid::RegistryList() + g_layer_shapes[])
    std::vector<RegisteredVocabItem> registered;
    std::vector<const char*>         layer_shape_templates;

    // runtime config snapshot (HostScheduler::ReadAgentRtCfg, device 0)
    RuntimeConfig runtime;
    bool          runtime_read_ok;

    // enabled-coordination accepted snapshot. Backed by HostScheduler's
    // host-side accepted mirror, not HBM: successful enable/disable/update
    // calls update the mirror only after all devices ack Ok, and readback holds
    // the same host mutex. Empty slots have configured=false; disabled but
    // previously accepted slots have configured=true, enabled=false.
    std::vector<EnabledCoordSnapshotItem> enabled_coords;
    bool enabled_snapshot_available;
};

// ---- TapidRuntime facade -------------------------------------------------

class TapidRuntime {
public:
    explicit TapidRuntime(HostScheduler& sched);

    // load_model: resolve each manifest LayerShapeRef against g_layer_shapes[],
    // call the template body to get a per-layer steps[] fragment, concatenate
    // fragments into a flat program (patching layer_idx + next_pc to absolute
    // indices), append the terminal tail, build a SetProgramPayload, and install
    // it through HostScheduler::set_program. The global reserve_peak[] suffix-max
    // (D6.10) is computed inside ValidateAndUnrollProgram during that set_program
    // call (one pass over the whole program from declared SOP demand) — load_model
    // does not re-derive it. Returns a valid ModelHandle on Ok, invalid on any
    // validation or ack failure (reason printed). No public set_program method.
    //
    // Multi-layer models use folded REPEAT sections; ValidateAndUnrollProgram
    // expands them and patches absolute next_pc fallthrough at load time.
    ModelHandle load_model(const ModelManifest& manifest,
                           std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    bool bind_weights(int logical_id, const WeightPoolDesc& desc,
                      std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));
    bool bind_weights_from_host(
        int logical_id, const HostWeightPoolDesc& desc,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));
    // C-EP1: bind the MoE expert weight table (spec §8.5). The caller owns the
    // per-expert device pointers (borrowed, never freed by TAPID). desc.bindings
    // is consumed during the call; slot packing into local_slot/entry happens here.
    bool bind_expert_weights(
        int logical_id, const ExpertWeightPoolDesc& desc,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));
    bool weights_bound() const;

    // Coordination control — delegate to HostScheduler. Caller supplies the
    // slot (the real HostScheduler API is caller-supplied-slot, not
    // runtime-allocated; the DESIGN §3.3 mock's runtime-allocated CoordSlot is
    // aspirational and is a 5b follow-up).
    HostCommandResult enable_coord(const EnableCoordPayload& payload,
                                   std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult disable_coord(uint16_t slot,
                                    std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));
    HostCommandResult update_coord_params(const UpdateCoordParamsPayload& payload,
                                          std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Runtime config — delegate to HostScheduler::update_config.
    HostCommandResult update_config(ConfigField field, uint32_t value,
                                    std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    // Read-only introspection (D6.13). Reads host registry mirrors + the
    // RegistryList for registered names/planes/ids, g_layer_shapes[] for
    // template names, RuntimeConfig via ReadAgentRtCfg, and the host-side
    // accepted enabled-coord mirror. Issues no control command.
    TapidConfigDump dump_config() const;

    // feed — copy host input into terminal pools. Wraps SubmitToken with an
    // auto-incrementing request_id (the RequestHandle is the correlation key).
    // Returns immediately; the data is drained asynchronously by the feeder.
    // Returns an invalid handle for a bad shape, or when nothing is loaded yet
    // (no load_model: the scheduler refuses the submit rather than parking it).
    RequestHandle feed(const InputBatch& batch);

    // gather — block until the request's result is ready or timeout fires.
    // Two-witness fetch: payload + terminal TokenId sidecar. One-shot: entry
    // removed on success. ok=false on timeout.
    OutputBatch gather(RequestHandle handle,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));

private:
    HostScheduler& sched_;
    ModelHandle    current_model_{};
    uint64_t       next_model_id_{1};
    uint64_t       next_request_id_{1};
    // True once load_model/feed has been called (both imply the scheduler is
    // launched). Guards dump_config's ReadAgentRtCfg against a pre-Initialize
    // nullptr deref (agents_[0] is null until HostScheduler::Initialize).
    bool           runtime_ready_{false};
};

}  // namespace tapid

#endif  // TAPID_RUNTIME_API_CUH
