#ifndef TAPID_LAYER_SHAPE_CUH
#define TAPID_LAYER_SHAPE_CUH

// ====================================================================
// tapid/layer_shape.cuh — public Layer-shape template SDK surface
// (Step 6 §2.6 / D6.8-D6.10).
//
// A layer-shape template is REGISTERED COMPOSITION LOGIC: given structural
// hyperparameters and a placement/deployment plan, it emits the node-kind
// sequence for one repeated layer body AND derives that sequence's per-fragment
// boundary demand (recv-ring depths, carve-outs, declared reserve-peak hint).
// Templates are keyed by TOPOLOGY CLASS (DenseDecoderLayer, MoeEpDecoderLayer,
// ...), not by model name — two model families sharing a topology share one
// template (D6.8). A model manifest names a template id + hyperparameters; it
// does not author or reorder node kinds itself.
//
// HOST-ONLY. No __device__ symbol, no device table upload — a template is pure
// host logic producing steps[] + per-fragment demand data, consistent with
// "Pipeline is data, not code" (DESIGN §2.6). The host g_layer_shapes[] table
// is defined in src/core/host_side/tapid_layer_shape.cu (the same header/source split as
// tapid/registry.cuh + src/core/shared/registries.cu); a developer TU includes ONLY this
// header and registers a template with REGISTER_LAYER_SHAPE.
//
// Budget-derivation split (D6.10, decided 2026-07-03): the template's budget
// callback returns PER-FRAGMENT demand; load_model computes the GLOBAL
// reserve_peak[] suffix-max after concatenating all fragments into the whole
// program. A fragment cannot compute the suffix-max itself because the entry
// reservation at term_in spans the remaining FULL program, which crosses
// fragment boundaries. In this 5a slice the global suffix-max is computed
// inside ValidateAndUnrollProgram during the set_program call load_model issues
// (it iterates the whole concatenated steps[] using declared SOP demand) — so
// load_model does not re-derive it; it relies on that existing pass.
//
// A developer TU must NOT include private core headers (scheduler_daemons.cuh,
// coordinate_daemons.cuh, queue/scoreboard/pool internals); the boundary lint
// gate rejects such includes. This header pulls only the shared ABI
// (buffer_types.cuh for Step/BlockClass) and compile-time config (config.cuh).
// ====================================================================

#include <cstddef>
#include <cstdint>

#include "core/shared/config.cuh"
#include "core/shared/buffer_types.cuh"   // shared ABI: Step, BlockClass, STEP_FLAG_*
#include "core/shared/parallel_strategies.cuh"   // ParallelPlan (load-time deployment)

namespace tapid {

// Registry cap for distinct topology-class templates. Local to this plane
// (semantically distinct from MAX_LAYERS = model layer count). Generous for
// the topology-class granularity; centralize into config.cuh if a future
// carve needs it shared.
inline constexpr size_t MAX_LAYER_SHAPE = 32;

// LayerShapeId — the topology-class key a model manifest names. The canonical
// ids below cover the design's named topology classes; project-specific
// templates (e.g. a split Router->Dispatch decomposition, D6.11) start at
// 0x100. uint16_t pairs with the MAX_LAYER_SHAPE cap.
enum class LayerShapeId : uint16_t {
    Invalid             = 0,
    DenseDecoderLayer   = 1,
    MoeEpDecoderLayer   = 2,
    MoeTpDecoderLayer   = 3,
    // Project/test ids start at 0x100 (keeps the canonical range stable).
    TestLinearLayer     = 0x0100,
};

// Placement — the deployment plan a template's body/budget callbacks consume.
// Load-time declared (D6.4): not auto-detected, not mid-flight adaptive. The
// template stamps owner-group ids / Recombine destinations from this; runtime
// uses those stamps instead of inferring placement from traffic. 5a carries
// only the device/expert counts real templates read for fan-out sizing; 5b
// extends with owner-group / TP / EP layout tables.
struct Placement {
    uint32_t n_devices;          // deployment device count (5a: = MAX_DEVICES)
    uint32_t n_local_experts;    // per-device expert count (5a: N_LOCAL_EXPERT_PER_DEVICE)
    // Issue #187: the load-time parallel plan (TP/EP/PP/AFD). The template's
    // body/budget callbacks read this to shape per-rank head/intermediate widths
    // and boundary demand. Zero-init == MakeDefaultPlan() == single card.
    tapid::ps::ParallelPlan plan;
};

// BoundaryBudget — a template's PER-FRAGMENT demand (D6.10). load_model does
// NOT use these for the linear reserve_peak[] (that suffix-max is computed
// over the whole concatenated program from declared SOP block-sets inside
// ValidateAndUnrollProgram). These fields carry the cross-BOUNDARY sizing a
// fragment owns: recv-ring depths and carve-outs that the per-SOP block-set
// does not express. In the 5a slice recv-ring depth is a compile-time cap
// (N_RECV_RING_DEPTH), so these fields are declarative — load_model reads and
// can validate them, but they do not yet resize runtime tables. They become
// operative when 5b promotes recv-ring depth to a runtime-derived value.
struct BoundaryBudget {
    uint32_t dispatch_recv_ring_depth;   // X — dispatch boundary recv-ring demand (declarative in 5a)
    uint32_t combine_recv_ring_depth;    // Y — combine  boundary recv-ring demand (declarative in 5a)
    uint32_t carve_out_slabs;            // reserved carve-out slabs (5a: 0)
    uint32_t declared_reserve_peak_hint; // template's per-fragment reservation view (advisory; load_model owns global)
};

// LayerShapeBodyFn — emit ONE layer body's node-kind sequence into out_steps.
//   params    — topology-specific parameter blob (const void* so each topology
//               passes its own param struct, like the shared registrar's payload)
//   placement — deployment plan (D6.4)
//   out_steps — caller buffer of capacity `cap` (5a: MAX_SECTION_STEPS, so one
//               layer body fits one Pipeline section)
//   cap       — buffer capacity
// Returns the number of steps written (0 = bad params / error). The body sets
// node_kind + flags per step; layer_idx and next_pc are IGNORED here (load_model
// patches them when concatenating fragments into the whole program). A body
// MUST NOT mark its own steps terminal — the model terminal is appended by
// load_model as a separate tail.
using LayerShapeBodyFn = uint8_t (*)(const void* params, const Placement& placement,
                                     Step* out_steps, uint8_t cap);

// LayerShapeBudgetFn — derive the per-fragment BoundaryBudget for one layer
// body under the given params + placement. Called once per fragment (not per
// repeat) since the topology-class demand is param-driven, not repeat-driven.
using LayerShapeBudgetFn = BoundaryBudget (*)(const void* params, const Placement& placement);

struct LayerShapeEntry {
    LayerShapeId       id;
    LayerShapeBodyFn   body;
    LayerShapeBudgetFn budget;
    const char*        name;   // host-side name string for dump_config (D6.13)
    bool               available;
};

// Process-wide host table (defined in src/core/host_side/tapid_layer_shape.cu). A developer
// TU's REGISTER_LAYER_SHAPE static-init writes into this table; load_model
// reads it by sparse LayerShapeId. Host-only — no device upload.
extern LayerShapeEntry g_layer_shapes[MAX_LAYER_SHAPE];

// Register one topology-class template. Idempotent re-registration of the same
// (id, body, budget) is allowed; duplicate-different registrations of the same
// id are rejected (returns false). Public so a test can call it directly.
bool RegisterLayerShape(LayerShapeId id, LayerShapeBodyFn body,
                        LayerShapeBudgetFn budget, const char* name);

// Resolve a template by id. Returns nullptr when the id is out of cap or no
// template is registered for it. load_model uses this to resolve each
// manifest LayerShapeRef; a missing template is an explicit load error.
const LayerShapeEntry* LookupLayerShape(LayerShapeId id);

// LayerShapeAutoReg — static-init hook behind REGISTER_LAYER_SHAPE. Host-only
// (no __device__ symbol, no cudaMemcpyFromSymbol — a template is pure host
// logic). Constructed at static-init so load_model sees the entry before the
// first load_model call (same ordering property the SOP host mirror relies on).
struct LayerShapeAutoReg {
    LayerShapeAutoReg(LayerShapeId id, LayerShapeBodyFn body,
                      LayerShapeBudgetFn budget, const char* name) {
        RegisterLayerShape(id, body, budget, name);
    }
};

}  // namespace tapid

// REGISTER_LAYER_SHAPE(tag, shape_id, body_fn, budget_fn)
//   tag       — unique C identifier for this registration (macro name-mangling only)
//   shape_id  — the LayerShapeId (topology class) this template serves
//   body_fn   — LayerShapeBodyFn: emits the per-layer node-kind sequence
//   budget_fn — LayerShapeBudgetFn: derives per-fragment BoundaryBudget
//
// Creates a host-only static registrar; no device symbol, no recompile floor
// beyond linking the authoring TU. A model manifest naming this shape_id
// produces a correctly-ordered, correctly-budgeted steps[] fragment without
// editing load_model (D6.7/D6.8). The body+budget pair is atomic per id: a
// split decomposition must register its OWN id + pair, never borrow a fused
// template's budget (D6.11).
#define REGISTER_LAYER_SHAPE(tag, shape_id, body_fn, budget_fn)                   \
    static ::tapid::LayerShapeAutoReg _tapid_ls_reg_##tag{                        \
        (shape_id), (body_fn), (budget_fn), #tag}

#endif  // TAPID_LAYER_SHAPE_CUH
