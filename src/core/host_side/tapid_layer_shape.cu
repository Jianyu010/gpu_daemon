// tapid_layer_shape.cu — Phase 5a Step 6: layer-shape template registry storage.
//
// Host-only storage for the tapid::g_layer_shapes[] table behind
// REGISTER_LAYER_SHAPE (include/tapid/layer_shape.cuh). No device symbol, no
// cudaMemcpyFromSymbol — a layer-shape template is pure host logic producing
// steps[] + per-fragment BoundaryBudget data (DESIGN_step6 §2.6). This file
// mirrors the tapid/registry.cuh + src/core/shared/registries.cu split: the header exposes
// the public surface; this TU owns the single process-wide table so a static
// registrar in a developer TU writes into one instance under RDC.

#include <cstdint>
#include <cstring>

#include "tapid/layer_shape.cuh"

namespace tapid {

// Single process-wide table. zero-init: available=false everywhere. The table
// is capped by number of registered topology classes, not by numeric id; ids
// are sparse because project/test templates start at 0x100.
LayerShapeEntry g_layer_shapes[MAX_LAYER_SHAPE];

bool RegisterLayerShape(LayerShapeId id, LayerShapeBodyFn body,
                        LayerShapeBudgetFn budget, const char* name)
{
    if (id == LayerShapeId::Invalid) return false;
    if (body == nullptr || budget == nullptr || name == nullptr) return false;

    LayerShapeEntry* free_slot = nullptr;
    for (size_t i = 0u; i < MAX_LAYER_SHAPE; i++) {
        LayerShapeEntry& slot = g_layer_shapes[i];
        if (!slot.available) {
            if (free_slot == nullptr) free_slot = &slot;
            continue;
        }
        if (slot.id == id) {
            // Idempotent re-registration of the same triple is allowed (a TU may be
            // included into several translation units of one binary). A different
            // body/budget for an already-taken id is a real conflict.
            const bool same = (slot.body == body && slot.budget == budget);
            if (!same) return false;
            return true;   // already registered identically
        }
    }
    if (free_slot == nullptr) return false;

    free_slot->id        = id;
    free_slot->body      = body;
    free_slot->budget    = budget;
    free_slot->name      = name;
    free_slot->available = true;
    return true;
}

const LayerShapeEntry* LookupLayerShape(LayerShapeId id)
{
    if (id == LayerShapeId::Invalid) return nullptr;
    for (size_t i = 0u; i < MAX_LAYER_SHAPE; i++) {
        if (g_layer_shapes[i].available && g_layer_shapes[i].id == id) {
            return &g_layer_shapes[i];
        }
    }
    return nullptr;
}

}  // namespace tapid
