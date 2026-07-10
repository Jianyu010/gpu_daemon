#include "tapid/model_format_hf_qwen.cuh"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace tapid {
namespace phase5b {
namespace {

void SetError(ModelFormatError& err, ModelLoadStatus status, const std::string& detail)
{
    err.status = status;
    err.detail = detail;
}

void ClearError(ModelFormatError& err)
{
    err.status = ModelLoadStatus::Ok;
    err.detail.clear();
}

bool StartsWith(const std::string& s, const std::string& prefix)
{
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool EndsWith(const std::string& s, const std::string& suffix)
{
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string JsonKey(const std::string& key)
{
    return "\"" + key + "\"";
}

size_t SkipWs(const std::string& s, size_t pos)
{
    while (pos < s.size() && std::isspace((unsigned char)s[pos])) pos++;
    return pos;
}

bool ParseJsonStringAt(const std::string& s, size_t& pos, std::string& out)
{
    pos = SkipWs(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    pos++;
    std::string v;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') {
            out = v;
            return true;
        }
        if (c == '\\' && pos < s.size()) {
            v.push_back(s[pos++]);
        } else {
            v.push_back(c);
        }
    }
    return false;
}

bool FindValueStart(const std::string& json, const std::string& key, size_t& pos)
{
    size_t k = json.find(JsonKey(key));
    if (k == std::string::npos) return false;
    size_t colon = json.find(':', k + key.size() + 2u);
    if (colon == std::string::npos) return false;
    pos = SkipWs(json, colon + 1u);
    return pos < json.size();
}

bool ExtractString(const std::string& json, const std::string& key, std::string& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    return ParseJsonStringAt(json, pos, out);
}

bool ExtractBool(const std::string& json, const std::string& key, bool& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    if (json.compare(pos, 4u, "true") == 0) {
        out = true;
        return true;
    }
    if (json.compare(pos, 5u, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool ExtractUint(const std::string& json, const std::string& key, uint32_t& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    char* end = nullptr;
    unsigned long v = std::strtoul(json.c_str() + pos, &end, 10);
    if (end == json.c_str() + pos) return false;
    out = (uint32_t)v;
    return true;
}

bool ExtractUint64(const std::string& json, const std::string& key, uint64_t& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    char* end = nullptr;
    double v = std::strtod(json.c_str() + pos, &end);
    if (end == json.c_str() + pos || v < 0.0) return false;
    out = (uint64_t)v;
    return true;
}

bool ExtractStringArray(const std::string& json, const std::string& key,
                        std::vector<std::string>& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    if (json[pos] != '[') return false;
    pos++;
    out.clear();
    while (pos < json.size()) {
        pos = SkipWs(json, pos);
        if (pos < json.size() && json[pos] == ']') return true;
        std::string item;
        if (!ParseJsonStringAt(json, pos, item)) return false;
        out.push_back(item);
        pos = SkipWs(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            pos++;
            continue;
        }
        if (pos < json.size() && json[pos] == ']') return true;
        return false;
    }
    return false;
}

bool ExtractUint64Array(const std::string& json, const std::string& key,
                        std::vector<uint64_t>& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    if (json[pos] != '[') return false;
    pos++;
    out.clear();
    while (pos < json.size()) {
        pos = SkipWs(json, pos);
        if (pos < json.size() && json[pos] == ']') return true;
        char* end = nullptr;
        unsigned long long v = std::strtoull(json.c_str() + pos, &end, 10);
        if (end == json.c_str() + pos) return false;
        out.push_back((uint64_t)v);
        pos = (size_t)(end - json.c_str());
        pos = SkipWs(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            pos++;
            continue;
        }
        if (pos < json.size() && json[pos] == ']') return true;
        return false;
    }
    return false;
}

bool FindObjectBody(const std::string& json, const std::string& key, std::string& out)
{
    size_t pos = 0;
    if (!FindValueStart(json, key, pos)) return false;
    if (json[pos] != '{') return false;
    size_t begin = pos + 1u;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (; pos < json.size(); pos++) {
        char c = json[pos];
        if (in_string) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) {
                out = json.substr(begin, pos - begin);
                return true;
            }
        }
    }
    return false;
}

bool DTypeFromString(const std::string& s, DType& dtype)
{
    if (s == "bfloat16" || s == "BF16") {
        dtype = DType::BF16;
        return true;
    }
    if (s == "float16" || s == "F16" || s == "FP16") {
        dtype = DType::F16;
        return true;
    }
    if (s == "float32" || s == "F32" || s == "FP32") {
        dtype = DType::F32;
        return true;
    }
    if (s == "I32") {
        dtype = DType::I32;
        return true;
    }
    if (s == "U8") {
        dtype = DType::U8;
        return true;
    }
    return false;
}

bool ContainsTensor(const SafetensorsIndex& idx, const std::string& name)
{
    return std::any_of(idx.tensors.begin(), idx.tensors.end(),
                       [&](const TensorIndexEntry& e) { return e.name == name; });
}

std::string LayerPrefix(uint32_t layer)
{
    std::ostringstream os;
    os << "model.language_model.layers." << layer << ".";
    return os.str();
}

bool RequireTensor(const SafetensorsIndex& idx, const std::string& name, ModelFormatError& err)
{
    if (ContainsTensor(idx, name)) return true;
    SetError(err, ModelLoadStatus::MissingTensor, "missing tensor: " + name);
    return false;
}

bool ParseLayerName(const std::string& name, const std::string& suffix, QwenTensorKind kind,
                    QwenTensorKey& out)
{
    constexpr const char* prefix = "model.language_model.layers.";
    if (!StartsWith(name, prefix) || !EndsWith(name, suffix)) return false;
    size_t p = std::char_traits<char>::length(prefix);
    char* end = nullptr;
    unsigned long layer = std::strtoul(name.c_str() + p, &end, 10);
    if (end == name.c_str() + p || end == nullptr || *end != '.') return false;
    const std::string got_suffix = name.substr((size_t)(end - name.c_str()) + 1u);
    if (got_suffix != suffix) return false;
    out.kind = kind;
    out.layer_idx = (uint32_t)layer;
    return true;
}

}  // namespace

bool ParseQwenConfigJson(const std::string& json, QwenTextConfig& out, ModelFormatError& err)
{
    ClearError(err);
    out = QwenTextConfig{};

    std::string top_model_type;
    if (!ExtractString(json, "model_type", top_model_type)) {
        SetError(err, ModelLoadStatus::InvalidJson, "missing model_type");
        return false;
    }
    if (top_model_type != "qwen3_5_moe") {
        SetError(err, ModelLoadStatus::UnsupportedModelFormat,
                 "unsupported model_type: " + top_model_type);
        return false;
    }

    std::string text;
    if (!FindObjectBody(json, "text_config", text)) {
        SetError(err, ModelLoadStatus::InvalidJson, "missing text_config");
        return false;
    }

    std::string text_model_type;
    if (!ExtractString(text, "model_type", text_model_type) ||
        text_model_type != "qwen3_5_moe_text") {
        SetError(err, ModelLoadStatus::UnsupportedModelFormat,
                 "unsupported text model_type: " + text_model_type);
        return false;
    }

    std::string dtype_s;
    if (!ExtractString(text, "dtype", dtype_s) || !DTypeFromString(dtype_s, out.dtype)) {
        SetError(err, ModelLoadStatus::UnsupportedDType,
                 "unsupported dtype: " + dtype_s);
        return false;
    }

    if (!ExtractUint(text, "hidden_size", out.hidden_size) ||
        !ExtractUint(text, "vocab_size", out.vocab_size) ||
        !ExtractUint(text, "num_hidden_layers", out.num_hidden_layers) ||
        !ExtractUint(text, "num_attention_heads", out.num_attention_heads) ||
        !ExtractUint(text, "num_key_value_heads", out.num_key_value_heads) ||
        !ExtractUint(text, "num_experts", out.num_experts) ||
        !ExtractUint(text, "num_experts_per_tok", out.num_experts_per_tok) ||
        !ExtractUint(text, "moe_intermediate_size", out.moe_intermediate_size) ||
        !ExtractUint(text, "shared_expert_intermediate_size", out.shared_expert_intermediate_size) ||
        !ExtractBool(text, "tie_word_embeddings", out.tie_word_embeddings)) {
        SetError(err, ModelLoadStatus::InvalidJson, "missing required text_config scalar");
        return false;
    }

    std::vector<std::string> layer_types_s;
    if (!ExtractStringArray(text, "layer_types", layer_types_s)) {
        SetError(err, ModelLoadStatus::InvalidJson, "missing layer_types");
        return false;
    }
    if (layer_types_s.size() != out.num_hidden_layers) {
        SetError(err, ModelLoadStatus::InvalidJson, "layer_types length != num_hidden_layers");
        return false;
    }

    out.layer_types.reserve(layer_types_s.size());
    for (const std::string& lt : layer_types_s) {
        if (lt == "linear_attention") out.layer_types.push_back(QwenLayerType::LinearAttention);
        else if (lt == "full_attention") out.layer_types.push_back(QwenLayerType::FullAttention);
        else {
            SetError(err, ModelLoadStatus::UnsupportedModelFeature,
                     "unsupported layer type: " + lt);
            return false;
        }
    }

    out.format = ModelFormat::HuggingFaceQwen36Moe;
    out.has_vision_config = json.find(JsonKey("vision_config")) != std::string::npos;
    return true;
}

bool ParseSafetensorsIndexJson(const std::string& json, SafetensorsIndex& out,
                               ModelFormatError& err)
{
    ClearError(err);
    out = SafetensorsIndex{};

    std::string metadata;
    if (FindObjectBody(json, "metadata", metadata)) {
        ExtractUint64(metadata, "total_size", out.total_size_bytes);
    }

    std::string weight_map;
    if (!FindObjectBody(json, "weight_map", weight_map)) {
        SetError(err, ModelLoadStatus::InvalidJson, "missing weight_map");
        return false;
    }

    size_t pos = 0;
    while (pos < weight_map.size()) {
        pos = SkipWs(weight_map, pos);
        if (pos >= weight_map.size()) break;
        if (weight_map[pos] == ',') {
            pos++;
            continue;
        }
        std::string name;
        if (!ParseJsonStringAt(weight_map, pos, name)) break;
        pos = SkipWs(weight_map, pos);
        if (pos >= weight_map.size() || weight_map[pos] != ':') {
            SetError(err, ModelLoadStatus::InvalidJson, "bad weight_map entry");
            return false;
        }
        pos++;
        std::string shard;
        if (!ParseJsonStringAt(weight_map, pos, shard)) {
            SetError(err, ModelLoadStatus::InvalidJson, "bad weight_map shard");
            return false;
        }
        out.tensors.push_back(TensorIndexEntry{name, shard});
        pos = SkipWs(weight_map, pos);
        if (pos < weight_map.size() && weight_map[pos] == ',') pos++;
    }

    return true;
}

bool ClassifyQwenTensorName(const std::string& name, QwenTensorKey& out)
{
    out = QwenTensorKey{};
    if (name == "model.language_model.embed_tokens.weight") {
        out.kind = QwenTensorKind::EmbedTokens;
        return true;
    }
    if (name == "lm_head.weight") {
        out.kind = QwenTensorKind::LmHead;
        return true;
    }
    if (name == "model.language_model.norm.weight") {
        out.kind = QwenTensorKind::FinalNorm;
        return true;
    }

    return ParseLayerName(name, "input_layernorm.weight", QwenTensorKind::InputLayerNorm, out) ||
           ParseLayerName(name, "post_attention_layernorm.weight", QwenTensorKind::PostAttentionLayerNorm, out) ||
           ParseLayerName(name, "linear_attn.in_proj_qkv.weight", QwenTensorKind::LinearAttentionInProjQkv, out) ||
           ParseLayerName(name, "linear_attn.out_proj.weight", QwenTensorKind::LinearAttentionOutProj, out) ||
           ParseLayerName(name, "self_attn.q_proj.weight", QwenTensorKind::SelfAttentionQProj, out) ||
           ParseLayerName(name, "self_attn.k_proj.weight", QwenTensorKind::SelfAttentionKProj, out) ||
           ParseLayerName(name, "self_attn.v_proj.weight", QwenTensorKind::SelfAttentionVProj, out) ||
           ParseLayerName(name, "self_attn.o_proj.weight", QwenTensorKind::SelfAttentionOProj, out) ||
           ParseLayerName(name, "self_attn.q_norm.weight", QwenTensorKind::SelfAttentionQNorm, out) ||
           ParseLayerName(name, "self_attn.k_norm.weight", QwenTensorKind::SelfAttentionKNorm, out) ||
           ParseLayerName(name, "mlp.gate.weight", QwenTensorKind::RouterGate, out) ||
           ParseLayerName(name, "mlp.experts.gate_up_proj", QwenTensorKind::StackedExpertGateUp, out) ||
           ParseLayerName(name, "mlp.experts.down_proj", QwenTensorKind::StackedExpertDown, out) ||
           ParseLayerName(name, "mlp.shared_expert.gate_proj.weight", QwenTensorKind::SharedExpertGate, out) ||
           ParseLayerName(name, "mlp.shared_expert.up_proj.weight", QwenTensorKind::SharedExpertUp, out) ||
           ParseLayerName(name, "mlp.shared_expert.down_proj.weight", QwenTensorKind::SharedExpertDown, out) ||
           ParseLayerName(name, "mlp.shared_expert_gate.weight", QwenTensorKind::SharedExpertGateScore, out);
}

bool ValidateQwenTensorCoverage(const QwenTextConfig& cfg, const SafetensorsIndex& idx,
                                ModelFormatError& err)
{
    ClearError(err);
    if (!RequireTensor(idx, "model.language_model.embed_tokens.weight", err) ||
        !RequireTensor(idx, "model.language_model.norm.weight", err)) {
        return false;
    }
    if (!cfg.tie_word_embeddings && !RequireTensor(idx, "lm_head.weight", err)) {
        return false;
    }

    for (uint32_t layer = 0; layer < cfg.num_hidden_layers; layer++) {
        const std::string p = LayerPrefix(layer);
        if (!RequireTensor(idx, p + "input_layernorm.weight", err) ||
            !RequireTensor(idx, p + "post_attention_layernorm.weight", err) ||
            !RequireTensor(idx, p + "mlp.gate.weight", err) ||
            !RequireTensor(idx, p + "mlp.experts.gate_up_proj", err) ||
            !RequireTensor(idx, p + "mlp.experts.down_proj", err) ||
            !RequireTensor(idx, p + "mlp.shared_expert.gate_proj.weight", err) ||
            !RequireTensor(idx, p + "mlp.shared_expert.up_proj.weight", err) ||
            !RequireTensor(idx, p + "mlp.shared_expert.down_proj.weight", err) ||
            !RequireTensor(idx, p + "mlp.shared_expert_gate.weight", err)) {
            return false;
        }

        if (cfg.layer_types[layer] == QwenLayerType::LinearAttention) {
            if (!RequireTensor(idx, p + "linear_attn.in_proj_qkv.weight", err) ||
                !RequireTensor(idx, p + "linear_attn.out_proj.weight", err)) {
                return false;
            }
        } else {
            if (!RequireTensor(idx, p + "self_attn.q_proj.weight", err) ||
                !RequireTensor(idx, p + "self_attn.k_proj.weight", err) ||
                !RequireTensor(idx, p + "self_attn.v_proj.weight", err) ||
                !RequireTensor(idx, p + "self_attn.o_proj.weight", err) ||
                !RequireTensor(idx, p + "self_attn.q_norm.weight", err) ||
                !RequireTensor(idx, p + "self_attn.k_norm.weight", err)) {
                return false;
            }
        }
    }

    return true;
}

bool ParseSafetensorsHeaderBytes(const std::string& bytes, SafetensorsHeader& out,
                                 ModelFormatError& err)
{
    ClearError(err);
    out = SafetensorsHeader{};
    if (bytes.size() < 8u) {
        SetError(err, ModelLoadStatus::InvalidJson, "safetensors payload too small");
        return false;
    }

    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) {
        header_len |= ((uint64_t)(unsigned char)bytes[(size_t)i]) << (8 * i);
    }
    if (header_len > bytes.size() - 8u) {
        SetError(err, ModelLoadStatus::InvalidJson, "safetensors header length exceeds payload");
        return false;
    }

    const std::string header = bytes.substr(8u, (size_t)header_len);
    size_t pos = 0;
    while (pos < header.size()) {
        pos = header.find('"', pos);
        if (pos == std::string::npos) break;
        std::string name;
        if (!ParseJsonStringAt(header, pos, name)) break;
        pos = SkipWs(header, pos);
        if (pos >= header.size() || header[pos] != ':') continue;
        pos++;
        pos = SkipWs(header, pos);
        if (name == "__metadata__" || pos >= header.size() || header[pos] != '{') continue;

        int depth = 0;
        size_t obj_begin = pos + 1u;
        size_t scan = pos;
        for (; scan < header.size(); scan++) {
            if (header[scan] == '{') depth++;
            else if (header[scan] == '}') {
                depth--;
                if (depth == 0) break;
            }
        }
        if (scan >= header.size()) {
            SetError(err, ModelLoadStatus::InvalidJson, "bad safetensors tensor header");
            return false;
        }

        std::string body = header.substr(obj_begin, scan - obj_begin);
        std::string dtype_s;
        std::vector<uint64_t> shape_v;
        std::vector<uint64_t> offsets;
        SafetensorsTensorHeader th{};
        th.name = name;
        if (!ExtractString(body, "dtype", dtype_s) || !DTypeFromString(dtype_s, th.dtype) ||
            !ExtractUint64Array(body, "shape", shape_v) ||
            !ExtractUint64Array(body, "data_offsets", offsets) ||
            offsets.size() != 2u || shape_v.size() > 4u || offsets[1] < offsets[0]) {
            SetError(err, ModelLoadStatus::InvalidJson, "bad safetensors tensor metadata: " + name);
            return false;
        }
        th.shape.rank = (uint32_t)shape_v.size();
        for (uint32_t i = 0; i < th.shape.rank; i++) th.shape.dim[i] = (uint32_t)shape_v[i];
        th.data_begin = offsets[0];
        th.data_end = offsets[1];
        th.nbytes = offsets[1] - offsets[0];
        out.tensors.push_back(th);
        pos = scan + 1u;
    }

    return true;
}

bool ValidatePlacementCapacity(const SafetensorsIndex& idx, PlacementProfile profile,
                               const PlacementCapacity& cap, ModelFormatError& err)
{
    ClearError(err);
    if (profile == PlacementProfile::Unsupported ||
        cap.n_devices == 0u || cap.n_devices > kMaxPlacementDevices) {
        SetError(err, ModelLoadStatus::InvalidPlacement, "invalid placement profile or device count");
        return false;
    }

    uint64_t total_capacity = 0;
    for (uint32_t i = 0; i < cap.n_devices; i++) total_capacity += cap.device_capacity_bytes[i];
    if (idx.total_size_bytes > total_capacity) {
        std::ostringstream os;
        os << "checkpoint requires " << idx.total_size_bytes
           << " bytes, placement capacity is " << total_capacity;
        SetError(err, ModelLoadStatus::CapacityExceeded, os.str());
        return false;
    }
    return true;
}

}  // namespace phase5b
}  // namespace tapid
