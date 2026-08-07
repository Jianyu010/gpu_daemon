#ifndef TAPID_CLIENTS_QWEN36_IDS_CUH
#define TAPID_CLIENTS_QWEN36_IDS_CUH

#include <cstdint>

#include "tapid/layer_shape.cuh"
#include "tapid/worker_op.cuh"

// Stable client-owned registry ranges for the Qwen3.6 dense-model pipeline.
// These values are wire-visible ABI: add new entries inside the ranges; never
// renumber an existing entry after it ships in a program/manifest.
namespace qwen36 {

constexpr uint16_t kWorkerOpBegin = 64u;
constexpr uint16_t kWorkerOpEnd = 95u;

constexpr FuncType RmsNorm = static_cast<FuncType>(kWorkerOpBegin + 0u);
constexpr FuncType DenseGemm = static_cast<FuncType>(kWorkerOpBegin + 1u);

constexpr uint16_t kBlockClassBegin = 48u;
constexpr uint16_t kBlockClassEnd = 55u;

constexpr BlockClass InputNormNode = static_cast<BlockClass>(kBlockClassBegin + 0u);
constexpr BlockClass PostAttentionNormNode = static_cast<BlockClass>(kBlockClassBegin + 1u);
constexpr BlockClass QueryNormNode = static_cast<BlockClass>(kBlockClassBegin + 2u);
constexpr BlockClass KeyNormNode = static_cast<BlockClass>(kBlockClassBegin + 3u);
constexpr BlockClass FinalNormNode = static_cast<BlockClass>(kBlockClassBegin + 4u);

// Project layer-shape ids are sparse uint16 values. 0x0100 is the generic
// runtime test and 0x0101 is the Phase-5a Step-6.5 pipeline; freeze 0x0102 for
// the Qwen RMSNorm vertical-slice watchdog and future first-slice manifests.
constexpr tapid::LayerShapeId RmsNormSliceShape =
    static_cast<tapid::LayerShapeId>(0x0102u);

static_assert(kWorkerOpEnd < MAX_WORKER_OP,
              "Qwen3.6 WorkerOP range exceeds the public registry cap");
static_assert(kWorkerOpEnd <= 0xFFu,
              "Qwen3.6 WorkerOP ids must fit FuncType's uint8_t wire ABI");
static_assert(kBlockClassEnd < MAX_BLOCK_CLASS,
              "Qwen3.6 BlockClass range exceeds the public SOP registry cap");

}  // namespace qwen36

#endif  // TAPID_CLIENTS_QWEN36_IDS_CUH
