// phase5b_step1_model_format_test.cu — host-side Phase 5b Step 1 adapter gate.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "models/model_assembly/qwen3_6_27b_dense/hf_format.cuh"

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const char* name, bool ok)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (ok) g_pass++;
    else g_fail++;
}

std::string qwen_config_fixture()
{
    return R"JSON({
      "architectures": ["Qwen3_5MoeForConditionalGeneration"],
      "model_type": "qwen3_5_moe",
      "text_config": {
        "dtype": "bfloat16",
        "hidden_size": 2048,
        "layer_types": ["linear_attention", "full_attention"],
        "model_type": "qwen3_5_moe_text",
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "shared_expert_intermediate_size": 512,
        "tie_word_embeddings": false,
        "vocab_size": 248320
      },
      "tie_word_embeddings": false,
      "vision_config": {"model_type": "qwen3_5_moe"}
    })JSON";
}

std::string qwen_index_fixture(bool include_lm_head = true)
{
    std::string head = include_lm_head ? R"JSON("lm_head.weight": "model-00002-of-00002.safetensors",)JSON" : "";
    return std::string(R"JSON({
      "metadata": {"total_size": 1024},
      "weight_map": {
        )JSON") + head + R"JSON(
        "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "model.language_model.norm.weight": "model-00002-of-00002.safetensors",

        "model.language_model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.linear_attn.out_proj.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.experts.down_proj": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.gate.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.post_attention_layernorm.weight": "model-00001-of-00002.safetensors",

        "model.language_model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.k_norm.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.k_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.q_norm.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.v_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.experts.down_proj": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.experts.gate_up_proj": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.gate.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.shared_expert.down_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.shared_expert.up_proj.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.mlp.shared_expert_gate.weight": "model-00002-of-00002.safetensors",
        "model.language_model.layers.1.post_attention_layernorm.weight": "model-00002-of-00002.safetensors"
      }
    })JSON";
}

std::string safetensors_fixture()
{
    const std::string header =
        R"JSON({"tensor":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}})JSON";
    std::string bytes(8, '\0');
    uint64_t n = (uint64_t)header.size();
    for (int i = 0; i < 8; i++) bytes[(size_t)i] = (char)((n >> (8 * i)) & 0xFFu);
    bytes += header;
    bytes += std::string(16, '\0');
    return bytes;
}

void test_parse_config()
{
    tapid::phase5b::QwenTextConfig cfg{};
    tapid::phase5b::ModelFormatError err{};
    bool ok = tapid::phase5b::ParseQwenConfigJson(qwen_config_fixture(), cfg, err);
    report("parse Qwen3.6 text config", ok &&
           cfg.format == tapid::ModelFormat::HuggingFaceQwen36Moe &&
           cfg.dtype == DType::BF16 &&
           cfg.num_hidden_layers == 2u &&
           cfg.hidden_size == 2048u &&
           cfg.num_experts == 256u &&
           cfg.num_experts_per_tok == 8u &&
           !cfg.tie_word_embeddings &&
           cfg.layer_types.size() == 2u &&
           cfg.layer_types[0] == tapid::phase5b::QwenLayerType::LinearAttention &&
           cfg.layer_types[1] == tapid::phase5b::QwenLayerType::FullAttention);
}

void test_parse_index_and_classify_names()
{
    tapid::phase5b::SafetensorsIndex idx{};
    tapid::phase5b::ModelFormatError err{};
    bool ok = tapid::phase5b::ParseSafetensorsIndexJson(qwen_index_fixture(), idx, err);
    tapid::phase5b::QwenTensorKey key{};
    bool cls = tapid::phase5b::ClassifyQwenTensorName(
        "model.language_model.layers.1.self_attn.q_proj.weight", key);
    report("parse safetensors index and classify full-attn tensor", ok &&
           idx.total_size_bytes == 1024ull &&
           idx.tensors.size() == 29u &&
           cls &&
           key.kind == tapid::phase5b::QwenTensorKind::SelfAttentionQProj &&
           key.layer_idx == 1u);
}

void test_required_tensor_coverage_and_untied_head()
{
    tapid::phase5b::QwenTextConfig cfg{};
    tapid::phase5b::ModelFormatError err{};
    bool ok = tapid::phase5b::ParseQwenConfigJson(qwen_config_fixture(), cfg, err);
    tapid::phase5b::SafetensorsIndex missing_head{};
    ok = ok && tapid::phase5b::ParseSafetensorsIndexJson(qwen_index_fixture(false), missing_head, err);
    bool coverage = tapid::phase5b::ValidateQwenTensorCoverage(cfg, missing_head, err);
    report("untied embedding requires lm_head tensor", ok && !coverage &&
           err.status == tapid::phase5b::ModelLoadStatus::MissingTensor &&
           err.detail.find("lm_head.weight") != std::string::npos);
}

void test_safetensors_header_and_capacity_validation()
{
    tapid::phase5b::SafetensorsHeader header{};
    tapid::phase5b::ModelFormatError err{};
    bool header_ok = tapid::phase5b::ParseSafetensorsHeaderBytes(
        safetensors_fixture(), header, err);

    tapid::phase5b::SafetensorsIndex idx{};
    bool index_ok = tapid::phase5b::ParseSafetensorsIndexJson(qwen_index_fixture(), idx, err);
    tapid::phase5b::PlacementCapacity cap{};
    cap.n_devices = 2u;
    cap.device_capacity_bytes[0] = 256u;
    cap.device_capacity_bytes[1] = 256u;
    bool capacity_ok = tapid::phase5b::ValidatePlacementCapacity(
        idx, tapid::phase5b::PlacementProfile::DpAttentionEpFfn, cap, err);

    report("safetensors header parse and full-checkpoint capacity failure", header_ok &&
           index_ok &&
           header.tensors.size() == 1u &&
           header.tensors[0].dtype == DType::BF16 &&
           header.tensors[0].shape.rank == 2u &&
           header.tensors[0].nbytes == 16u &&
           !capacity_ok &&
           err.status == tapid::phase5b::ModelLoadStatus::CapacityExceeded);
}

}  // namespace

int main()
{
    test_parse_config();
    test_parse_index_and_classify_names();
    test_required_tensor_coverage_and_untied_head();
    test_safetensors_header_and_capacity_validation();
    std::printf("phase5b_step1_model_format_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
