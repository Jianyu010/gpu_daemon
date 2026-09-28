#ifndef ROUTED_CARRIER_CUH
#define ROUTED_CARRIER_CUH

// ====================================================================
// Routed carrier layout (spec §8.3) — CORE-defined, model-agnostic.
//
// A router node produces a routed carrier: the DataBlock's payload columns
// (payload_count × payload_widths) followed by R routing slots. Each slot is
// {expert_id u32, weight f32, payload_idx u8}, packed as three float-width
// words so it rides the block's activation dtype with no sidecar. The whole
// carrier is stored F32 (the block dtype the router declares), so the slots are
// float bit-patterns: core_ep_dispatch reads them back with __float_as_uint.
//
// core_ep_dispatch only understands THIS slot format and the expert-id
// conventions below; it never needs to know the model's payload count/widths,
// R, or whether a shared/residual slot exists. Those are model decisions.
// ====================================================================

#include "config.cuh"
#include "buffer_types.cuh"

// EXpert-id conventions shared by model router and core_ep_dispatch.
static const uint32_t SHARED_EXPERT_ID = (uint32_t)MAX_EXPERTS_PER_LAYER;      // 256
// The self-lane residual contribution (weight 1 × residual payload). Distinct
// from every routed expert id and the shared id; core_ep_dispatch scatters it
// back to the originating device, never to an expert shard.
static const uint32_t EXPERT_SELF       = (uint32_t)MAX_EXPERTS_PER_LAYER + 1u; // 257

// One routing slot = 3 packed float-width words.
static const uint32_t ROUTED_SLOT_WORDS = 3u;

// Word offsets within a slot.
static const uint32_t ROUTED_SLOT_EXPERT = 0u;   // u32 expert_id
static const uint32_t ROUTED_SLOT_WEIGHT = 1u;   // f32 weight
static const uint32_t ROUTED_SLOT_PAYIDX = 2u;   // u8 payload_idx (stored as float bits)

// Slot s of a carrier row starts at payload_cols + s * ROUTED_SLOT_WORDS.
__host__ __device__ inline uint32_t RoutedSlotCol(uint32_t payload_cols, uint32_t slot)
{
    return payload_cols + slot * ROUTED_SLOT_WORDS;
}

// Write one routing slot into a carrier row (float* head of the row). expert_id
// and payload_idx are stored as raw bit patterns (__uint_as_float), read back with
// __float_as_uint — never interpreted as floats, so an id like 256/257 survives
// the round trip exactly.
__device__ inline void WriteRouteSlot(float* carrier_row, uint32_t slot_col,
                                      uint32_t expert_id, float weight, uint8_t payload_idx)
{
    carrier_row[slot_col + ROUTED_SLOT_EXPERT] = __uint_as_float(expert_id);
    carrier_row[slot_col + ROUTED_SLOT_WEIGHT] = weight;
    carrier_row[slot_col + ROUTED_SLOT_PAYIDX] = __uint_as_float((uint32_t)payload_idx);
}

// Read the expert id / weight / payload idx of a routing slot.
__device__ inline uint32_t ReadRouteSlotExpert(const float* carrier_row, uint32_t slot_col)
{
    return __float_as_uint(carrier_row[slot_col + ROUTED_SLOT_EXPERT]);
}
__device__ inline float ReadRouteSlotWeight(const float* carrier_row, uint32_t slot_col)
{
    return carrier_row[slot_col + ROUTED_SLOT_WEIGHT];
}
__device__ inline uint8_t ReadRouteSlotPayloadIdx(const float* carrier_row, uint32_t slot_col)
{
    return (uint8_t)__float_as_uint(carrier_row[slot_col + ROUTED_SLOT_PAYIDX]);
}

#endif  // ROUTED_CARRIER_CUH