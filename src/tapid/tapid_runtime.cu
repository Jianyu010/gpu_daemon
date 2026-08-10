// tapid_runtime.cu — Phase 5a Step 6: TapidRuntime facade implementation.
//
// Implements the public runtime API declared in include/tapid/runtime_api.cuh.
// This TU includes host_scheduler.cuh PRIVATELY (exactly like src/tapid_main.cu
// and src/main.cu already do) — the public facade header forward-declares
// HostScheduler so developer drop-in TUs never see private core. load_model
// resolves registered layer-shape templates, concatenates fragments into a flat
// program, and installs it through HostScheduler::set_program; the global
// reserve_peak[] suffix-max (D6.10) is computed inside ValidateAndUnrollProgram
// during that set_program call. coord/update_config/feed/gather delegate.

#include <cstdio>
#include <cstring>

#include <chrono>
#include <vector>

#include "host_scheduler.cuh"        // private core — impl TU only (facade header stays clean)
#include "pipeline_validate.cuh"     // ValidateAndUnrollProgram (host fail-fast + suffix-max)
#include "tapid/pipeline.cuh"        // PipelineBuilder (internal mechanism, D6.7)
#include "tapid/registry.cuh"        // RegistryList() — registered vocabulary dump
#include "tapid/layer_shape.cuh"     // g_layer_shapes, LookupLayerShape
#include "tapid/runtime_api.cuh"

namespace tapid {

namespace {

// Map a registrar Plane to a human-readable name for dump_config (D6.13).
const char* PlaneName(Plane p)
{
    switch (p) {
        case Plane::Sop:           return "Sop";
        case Plane::WorkerOp:      return "WorkerOp";
        case Plane::CoordTrigger:  return "CoordTrigger";
        case Plane::RequestOp:     return "RequestOp";
        case Plane::GrantOp:       return "GrantOp";
        case Plane::CoordProtocol: return "CoordProtocol";
        case Plane::HostSignal:    return "HostSignal";
    }
    return "?";
}

}  // namespace

TapidRuntime::TapidRuntime(HostScheduler& sched) : sched_(sched) {}

// ---- load_model ---------------------------------------------------------

ModelHandle TapidRuntime::load_model(const ModelManifest& manifest, std::chrono::milliseconds timeout)
{
    // CODEX-P1-003: the cold-load gate is owned by HostScheduler (lifetime
    // state), not by this facade. An empty DenseWeightSet on a scheduler that
    // already has a dense bundle installed is rejected as a follow-up that
    // would otherwise reuse the previous arena; a non-empty manifest on a
    // Poisoned scheduler (a previous install's CUDA side failed) is also
    // rejected — the caller must restart the HostScheduler.
    if (sched_.IsDenseLoadPoisoned()) {
        fprintf(stderr,
                "[tapid] load_model: HostScheduler is poisoned from a prior "
                "DenseWeight install; restart the scheduler before retrying\n");
        return ModelHandle{0, false};
    }
    if (manifest.dense_weights.n_tensors != 0u && sched_.IsDenseLoadInstalled()) {
        fprintf(stderr,
                "[tapid] load_model: DenseWeight is cold-load-only on a "
                "HostScheduler; restart the scheduler before replacing the "
                "dense model\n");
        return ModelHandle{0, false};
    }
    if (manifest.dense_weights.n_tensors == 0u && sched_.IsDenseLoadInstalled()) {
        // A follow-up program-only manifest cannot reuse the prior arena —
        // the cold-load contract requires a fresh scheduler. The tapid runtime
        // does not run two programs against the same dense bundle on the same
        // scheduler lifetime (P3-001).
        fprintf(stderr,
                "[tapid] load_model: a program-only manifest after a dense "
                "install is rejected under cold-load; restart the scheduler\n");
        return ModelHandle{0, false};
    }

    current_model_ = ModelHandle{0, false};

    if (manifest.n_layer_shapes == 0u || manifest.layer_shapes == nullptr) {
        fprintf(stderr, "[tapid] load_model: manifest has no layer_shapes\n");
        return current_model_;
    }

    if (manifest.n_layer_shapes + 1u > (uint32_t)MAX_PROGRAM_SECTIONS) {
        fprintf(stderr, "[tapid] load_model: %u layer-shape sections + terminal exceeds cap %zu\n",
                manifest.n_layer_shapes, MAX_PROGRAM_SECTIONS);
        return current_model_;
    }

    PipelineBuilder bld;
    bld.set_entry_pc(0u);
    uint32_t running_layer = 0u;
    uint32_t unrolled_steps = 0u;

    for (uint32_t li = 0u; li < manifest.n_layer_shapes; li++) {
        const LayerShapeRef& ref = manifest.layer_shapes[li];
        if (ref.count == 0u) {
            fprintf(stderr, "[tapid] load_model: layer-shape %u has zero repeat count\n", li);
            return current_model_;
        }
        const LayerShapeEntry* entry = LookupLayerShape(ref.shape);
        if (entry == nullptr) {
            fprintf(stderr, "[tapid] load_model: no layer-shape template registered for shape id %u\n",
                    (unsigned)ref.shape);
            return current_model_;
        }

        Step body[MAX_SECTION_STEPS];
        const uint8_t nbody = entry->body(ref.params, manifest.placement, body, (uint8_t)MAX_SECTION_STEPS);
        if (nbody == 0u) {
            fprintf(stderr, "[tapid] load_model: template '%s' body returned 0 steps (bad params?)\n",
                    entry->name ? entry->name : "?");
            return current_model_;
        }
        for (uint8_t i = 0u; i < nbody; i++) {
            if ((body[i].flags & STEP_FLAG_TERMINAL) != 0u) {
                fprintf(stderr, "[tapid] load_model: template '%s' body step %u is terminal; "
                        "load_model owns the terminal tail\n",
                        entry->name ? entry->name : "?", (unsigned)i);
                return current_model_;
            }
        }

        // Per-fragment boundary demand (D6.10). 5a: declarative — read for
        // validation, not yet wired to runtime recv-ring sizing (N_RECV_RING_DEPTH
        // is compile-time). load_model does NOT compute the global reserve_peak
        // here; that suffix-max is computed inside ValidateAndUnrollProgram
        // during the set_program call below, from declared SOP block-sets.
        const BoundaryBudget bb = entry->budget(ref.params, manifest.placement);
        (void)bb;

        const uint64_t section_steps = (uint64_t)nbody * (uint64_t)ref.count;
        if ((uint64_t)unrolled_steps + section_steps + 1ull > (uint64_t)MAX_PROGRAM_STEPS) {
            fprintf(stderr, "[tapid] load_model: unrolled program exceeds MAX_PROGRAM_STEPS=%zu\n",
                    MAX_PROGRAM_STEPS);
            return current_model_;
        }
        if (running_layer > 0xFFFFu) {
            fprintf(stderr, "[tapid] load_model: base layer %u exceeds uint16_t layer_idx\n",
                    running_layer);
            return current_model_;
        }
        if (ref.count > 1u && running_layer + ref.count - 1u > 0xFFFFu) {
            fprintf(stderr, "[tapid] load_model: repeated layers overflow uint16_t layer_idx\n");
            return current_model_;
        }

        bld.add_repeat_block(body, nbody, ref.count, (uint16_t)running_layer, 1u);
        running_layer += ref.count;
        unrolled_steps += (uint32_t)section_steps;
    }

    // Terminal tail: self-looping terminal-meta step. The REPEAT validator
    // patches the previous repeated body step to fall through to this absolute pc.
    Step term{};
    term.node_kind = manifest.terminal_kind;
    term.layer_idx = 0u;
    term.flags     = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META;
    term.next_pc   = unrolled_steps;   // self-loop terminal after unroll
    bld.add_flat_tail(&term, 1u);

    SetProgramPayload payload = bld.build();

    // Host fail-fast validation (no device round-trip). set_program re-runs this
    // internally; doing it here gives a clean, specific error before quiescing.
    ProgramUnroll unroll{};
    HostCommandResult vr = ValidateAndUnrollProgram(payload, unroll);
    if (vr != HostCommandResult::Ok) {
        fprintf(stderr, "[tapid] load_model: host validation rejected the program (result=%u)\n",
                (unsigned)vr);
        return current_model_;
    }

    // D6.10 sanity: the global reserve_peak[] suffix-max WAS computed over the
    // whole concatenated program (not per-fragment) — assert the entry budget
    // is non-zero and within the work-slab cap, proving the single-pass
    // computation ran. A fragment callback cannot produce this; load_model +
    // ValidateAndUnrollProgram own it.
    if (unroll.reserve_peak[unroll.entry_pc] == 0u ||
        unroll.reserve_peak[unroll.entry_pc] > (uint32_t)N_WORK_SLABS) {
        fprintf(stderr, "[tapid] load_model: derived reserve_peak[%u]=%u out of range (cap=%zu)\n",
                unroll.entry_pc, unroll.reserve_peak[unroll.entry_pc], N_WORK_SLABS);
        return current_model_;
    }

    // Validate every device projection before acquiring the model-load gate.
    // These checks are host-only and therefore remain retryable. Two facades
    // may validate concurrently, but only one can win TryBeginModelLoad below.
    const bool has_dense_weights = manifest.dense_weights.n_tensors != 0u;
    if (has_dense_weights) {
        for (uint32_t device = 0u; device < (uint32_t)MAX_DEVICES; device++) {
            DenseWeightPlan plan;
            std::string validation_error;
            if (!BuildDenseWeightPlan(
                    manifest.dense_weights, device, plan, &validation_error)) {
                fprintf(stderr,
                        "[tapid] load_model: DenseWeight validation failed on "
                        "logical device %u: %s\n",
                        device, validation_error.c_str());
                return current_model_;
            }
        }
    }

    // All manifests participate in the scheduler-owned gate, including an
    // empty DenseWeightSet. This closes the empty-manifest/new-facade race while
    // preserving retry after validation errors (which returned before here).
    std::string gate_error;
    if (!sched_.TryBeginModelLoad(&gate_error)) {
        fprintf(stderr, "[tapid] load_model: model-load gate rejected request: %s\n",
                gate_error.c_str());
        return current_model_;
    }

    bool dense_device_mutated = false;
    if (has_dense_weights) {
        std::string weight_error;
        if (!sched_.InstallDenseWeights(manifest.dense_weights, &weight_error)) {
            fprintf(stderr, "[tapid] load_model: DenseWeight install failed: %s\n",
                    weight_error.c_str());
            sched_.EndModelLoad();
            return current_model_;
        }
        dense_device_mutated = true;
    }

    // Install through the existing SetProgram host-command path. This quiesces
    // admission, validates + unrolls on every device, publishes the feeder
    // entry_pc only after all-device ack, then resumes admission. No public
    // set_program method exists on TapidRuntime (D6.7) — this is the ONLY
    // program-install path for a model.
    HostCommandResult r = sched_.set_program(payload, timeout);
    if (r != HostCommandResult::Ok) {
        fprintf(stderr, "[tapid] load_model: set_program ack failed (result=%u)\n", (unsigned)r);
        // Only a publish failure after dense device mutation poisons the dense
        // state. A program-only failure releases the transient gate and leaves
        // Idle so an ordinary corrected manifest can retry.
        if (dense_device_mutated) sched_.MarkDenseLoadPoisoned();
        sched_.EndModelLoad();
        return current_model_;
    }

    sched_.EndModelLoad();

    current_model_ = ModelHandle{next_model_id_++, true};
    runtime_ready_ = true;   // a loaded model implies the scheduler is launched
    return current_model_;
}

// ---- coordination control (delegate) ------------------------------------

HostCommandResult TapidRuntime::enable_coord(const EnableCoordPayload& payload,
                                             std::chrono::milliseconds timeout)
{
    return sched_.enable_coord(payload, timeout);
}

HostCommandResult TapidRuntime::disable_coord(uint16_t slot, std::chrono::milliseconds timeout)
{
    return sched_.disable_coord(slot, timeout);
}

HostCommandResult TapidRuntime::update_coord_params(const UpdateCoordParamsPayload& payload,
                                                    std::chrono::milliseconds timeout)
{
    return sched_.update_coord_params(payload, timeout);
}

// ---- runtime config (delegate) -----------------------------------------

HostCommandResult TapidRuntime::update_config(ConfigField field, uint32_t value,
                                              std::chrono::milliseconds timeout)
{
    return sched_.update_config(field, value, timeout);
}

// ---- introspection (D6.13) ----------------------------------------------

TapidConfigDump TapidRuntime::dump_config() const
{
    TapidConfigDump d{};
    // Compile-time caps (from config.cuh).
    d.max_block_class            = MAX_BLOCK_CLASS;
    d.max_program_steps          = MAX_PROGRAM_STEPS;
    d.max_program_sections       = MAX_PROGRAM_SECTIONS;
    d.max_section_steps          = MAX_SECTION_STEPS;
    d.max_coord_type             = MAX_COORD_TYPE;
    d.max_enabled_coords         = MAX_ENABLED_COORDS;
    d.coord_urgency_levels       = COORD_URGENCY_LEVELS;
    d.coord_user_words           = COORD_USER_WORDS;
    d.host_signal_payload_words  = HOST_SIGNAL_PAYLOAD_WORDS;
    // Issue #63: capacity vs realized topology, reported separately. The
    // logical->physical map covers only the active prefix.
    d.max_devices                = MAX_DEVICES;
    d.active_device_count        = sched_.active_device_count();
    for (uint32_t i = 0u; i < d.active_device_count; i++) {
        d.logical_to_physical_gpu.push_back(sched_.physical_gpu_id(i));
    }

    // Registered vocabulary: iterate the shared registrar list (SOP/WorkerOp/
    // CoordTrigger/RequestOp/GrantOp/CoordProtocol/HostSignal). Registrar entries
    // carry a host-side name string (D6.13), so this dumps human-readable.
    const RegistrationList& reg = RegistryList();
    for (uint32_t i = 0u; i < reg.n; i++) {
        const Registration& r = reg.items[i];
        RegisteredVocabItem item;
        item.plane = PlaneName(r.plane);
        item.id    = r.id;
        item.name  = r.name;
        d.registered.push_back(item);
    }

    // Layer-shape templates (separate host registry, D6.9).
    for (size_t i = 0u; i < MAX_LAYER_SHAPE; i++) {
        if (g_layer_shapes[i].available && g_layer_shapes[i].name != nullptr) {
            d.layer_shape_templates.push_back(g_layer_shapes[i].name);
        }
    }

    // Enabled-coordination accepted snapshot. This is a host-side mirror, not a
    // device/HBM read: HostScheduler updates it after all devices ack a coord
    // control command, under the same mutex used by readback.
    EnabledCoordEntry enabled_entries[MAX_ENABLED_COORDS]{};
    bool configured[MAX_ENABLED_COORDS]{};
    sched_.ReadEnabledCoordSnapshot(enabled_entries, configured, (uint32_t)MAX_ENABLED_COORDS);
    d.enabled_snapshot_available = true;
    d.enabled_coords.reserve(MAX_ENABLED_COORDS);
    for (uint16_t slot = 0u; slot < (uint16_t)MAX_ENABLED_COORDS; slot++) {
        const EnabledCoordEntry& e = enabled_entries[slot];
        EnabledCoordSnapshotItem item{};
        item.slot          = slot;
        item.configured    = configured[slot];
        item.enabled       = e.enabled != 0u;
        item.condition     = e.condition;
        item.raises        = e.raises;
        item.urgency_layer = e.urgency_layer;
        item.param_slot    = e.param_slot;
        item.generation    = e.generation;
        d.enabled_coords.push_back(item);
    }

    // Runtime config snapshot. ReadAgentRtCfg dereferences agents_[0], which is
    // nullptr before HostScheduler::Initialize — so only read once the scheduler
    // is known-running (load_model/feed imply that). Pre-launch dumps report
    // runtime_read_ok=false; a safe init-state accessor on HostScheduler would
    // remove this guard (deferred — adding one modifies a previous-step core
    // header, per the modify-core rule).
    d.runtime_read_ok = false;
    if (runtime_ready_) {
        d.runtime        = sched_.ReadAgentRtCfg(0);
        d.runtime_read_ok = true;
    }

    return d;
}

// ---- feed / gather (delegate) ------------------------------------------

RequestHandle TapidRuntime::feed(const InputBatch& batch)
{
    const uint64_t rid = next_request_id_++;
    sched_.SubmitToken(rid, batch.data, batch.n_elements, batch.expert_hint, batch.n_rows);
    runtime_ready_ = true;   // feed implies the scheduler is launched
    return RequestHandle{rid, true};
}

OutputBatch TapidRuntime::gather(RequestHandle handle, std::chrono::milliseconds timeout)
{
    OutputBatch out{};
    out.ok = false;
    if (!handle.valid) return out;
    out.ok = sched_.FetchResultWithTokenIds(handle.request_id, out.payload, out.token_ids, timeout);
    return out;
}

}  // namespace tapid
