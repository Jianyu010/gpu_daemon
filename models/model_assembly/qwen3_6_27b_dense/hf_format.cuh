#ifndef MODELS_HF_FORMAT_CUH
#define MODELS_HF_FORMAT_CUH

#include <cstdint>
#include <string>
#include <vector>

// DType only; a model-side file must not reach into core/ directly (Phase 3
// core/model boundary — see tests/ut/source_contracts/sdk_boundary_lint.sh, tests/ut/source_contracts/core_model_boundary.sh).
// tapid/weights.cuh is the public DenseWeight surface and re-exports DType via
// its own core/shared/buffer_types.cuh include.
#include "tapid/weights.cuh"

namespace tapid {

enum class ModelFormat : uint16_t {
    Unsupported = 0,
    HuggingFaceQwen36Moe = 1,
};

namespace phase5b {

constexpr uint32_t kNoLayer = 0xFFFF'FFFFu;
constexpr uint32_t kMaxPlacementDevices = 16u;

enum class ModelLoadStatus : uint16_t {
    Ok = 0,
    UnsupportedModelFormat,
    UnsupportedModelFeature,
    MissingTensor,
    ShapeMismatch,
    UnsupportedDType,
    InvalidJson,
    InvalidPlacement,
    CapacityExceeded,
};

struct ModelFormatError {
    ModelLoadStatus status{ModelLoadStatus::Ok};
    std::string detail;
};

enum class QwenLayerType : uint16_t {
    LinearAttention = 0,
    FullAttention = 1,
};

enum class QwenTensorKind : uint16_t {
    Unknown = 0,
    EmbedTokens,
    LmHead,
    FinalNorm,
    InputLayerNorm,
    PostAttentionLayerNorm,
    LinearAttentionInProjQkv,
    LinearAttentionOutProj,
    SelfAttentionQProj,
    SelfAttentionKProj,
    SelfAttentionVProj,
    SelfAttentionOProj,
    SelfAttentionQNorm,
    SelfAttentionKNorm,
    RouterGate,
    StackedExpertGateUp,
    StackedExpertDown,
    SharedExpertGate,
    SharedExpertUp,
    SharedExpertDown,
    SharedExpertGateScore,
};

struct QwenTextConfig {
    ModelFormat format{ModelFormat::Unsupported};
    DType dtype{DType::F32};
    uint32_t hidden_size{0};
    uint32_t vocab_size{0};
    uint32_t num_hidden_layers{0};
    uint32_t num_attention_heads{0};
    uint32_t num_key_value_heads{0};
    uint32_t num_experts{0};
    uint32_t num_experts_per_tok{0};
    uint32_t moe_intermediate_size{0};
    uint32_t shared_expert_intermediate_size{0};
    bool tie_word_embeddings{false};
    bool has_vision_config{false};
    std::vector<QwenLayerType> layer_types;
};

struct QwenTensorKey {
    QwenTensorKind kind{QwenTensorKind::Unknown};
    uint32_t layer_idx{kNoLayer};
};

struct TensorIndexEntry {
    std::string name;
    std::string shard;
};

struct SafetensorsIndex {
    uint64_t total_size_bytes{0};
    std::vector<TensorIndexEntry> tensors;
};

struct SafetensorsTensorHeader {
    std::string name;
    DType dtype{DType::F32};
    Shape shape{};
    uint64_t data_begin{0};
    uint64_t data_end{0};
    uint64_t nbytes{0};
};

struct SafetensorsHeader {
    std::vector<SafetensorsTensorHeader> tensors;
};

enum class PlacementProfile : uint16_t {
    Unsupported = 0,
    DpAttentionEpFfn = 1,
    Afd = 2,
};

struct PlacementCapacity {
    uint32_t n_devices{0};
    uint64_t device_capacity_bytes[kMaxPlacementDevices]{};
};

bool ParseQwenConfigJson(const std::string& json, QwenTextConfig& out,
                         ModelFormatError& err);
bool ParseSafetensorsIndexJson(const std::string& json, SafetensorsIndex& out,
                               ModelFormatError& err);
bool ParseSafetensorsHeaderBytes(const std::string& bytes, SafetensorsHeader& out,
                                 ModelFormatError& err);
bool ClassifyQwenTensorName(const std::string& name, QwenTensorKey& out);
bool ValidateQwenTensorCoverage(const QwenTextConfig& cfg, const SafetensorsIndex& idx,
                                ModelFormatError& err);
bool ValidatePlacementCapacity(const SafetensorsIndex& idx, PlacementProfile profile,
                               const PlacementCapacity& cap, ModelFormatError& err);

}  // namespace phase5b
}  // namespace tapid

#endif  // MODELS_HF_FORMAT_CUH
