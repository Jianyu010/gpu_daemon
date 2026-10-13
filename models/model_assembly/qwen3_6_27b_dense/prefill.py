"""Shared contracts for the issue #121 real Qwen3.6-27B prefill comparison."""

from __future__ import annotations


MODEL_ID = "Qwen/Qwen3.6-27B"
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
HIDDEN = 5120
INTERMEDIATE = 17408
NUM_LAYERS = 64
VOCAB = 248320
FINAL_NORM_NAME = "model.language_model.norm.weight"
LM_HEAD_NAME = "lm_head.weight"
REFERENCE_ARTIFACT_SCHEMA = "tapid.qwen36.prefill.reference.v1"
TAPID_ARTIFACT_SCHEMA = "tapid.qwen36.prefill.output.v1"
TP_PARTIAL_MARK = 0x08


def load_prompts(path) -> list[str]:
    import json
    from pathlib import Path

    prompts = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or len(prompts) != 10:
        raise ValueError("prompt file must be a JSON list containing exactly 10 prompts")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("every prompt must be a nonempty string")
    if len(set(prompts)) != len(prompts):
        raise ValueError("prompts must be unique")
    return prompts


def prompts_sha256(prompts: list[str]) -> str:
    import hashlib
    import json

    encoded = json.dumps(
        prompts, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_full_attention_layer(layer: int) -> bool:
    if not 0 <= layer < NUM_LAYERS:
        raise ValueError(f"layer must be in [0, {NUM_LAYERS}), got {layer}")
    return (layer + 1) % 4 == 0


def layer_tensor_names(layer: int, layer_type: str) -> dict[str, str]:
    """Return exact official-checkpoint names for one decoder layer."""

    actual = "full_attention" if is_full_attention_layer(layer) else "linear_attention"
    if layer_type != actual:
        raise ValueError(
            f"layer {layer} is {actual}, not requested {layer_type}"
        )
    prefix = f"model.language_model.layers.{layer}"
    names = {
        "input_norm": f"{prefix}.input_layernorm.weight",
        "post_norm": f"{prefix}.post_attention_layernorm.weight",
        "mlp_gate": f"{prefix}.mlp.gate_proj.weight",
        "mlp_up": f"{prefix}.mlp.up_proj.weight",
        "mlp_down": f"{prefix}.mlp.down_proj.weight",
    }
    if layer_type == "linear_attention":
        names.update({
            "in_proj_qkv": f"{prefix}.linear_attn.in_proj_qkv.weight",
            "in_proj_z": f"{prefix}.linear_attn.in_proj_z.weight",
            "in_proj_b": f"{prefix}.linear_attn.in_proj_b.weight",
            "in_proj_a": f"{prefix}.linear_attn.in_proj_a.weight",
            "conv": f"{prefix}.linear_attn.conv1d.weight",
            "a_log": f"{prefix}.linear_attn.A_log",
            "dt_bias": f"{prefix}.linear_attn.dt_bias",
            "gate_norm": f"{prefix}.linear_attn.norm.weight",
            "gdn_out": f"{prefix}.linear_attn.out_proj.weight",
        })
    else:
        names.update({
            "attn_q": f"{prefix}.self_attn.q_proj.weight",
            "attn_k": f"{prefix}.self_attn.k_proj.weight",
            "attn_v": f"{prefix}.self_attn.v_proj.weight",
            "attn_o": f"{prefix}.self_attn.o_proj.weight",
            "attn_q_norm": f"{prefix}.self_attn.q_norm.weight",
            "attn_k_norm": f"{prefix}.self_attn.k_norm.weight",
        })
    return names


def required_tensor_names(*, include_lm_head: bool = False) -> list[str]:
    names = []
    for layer in range(NUM_LAYERS):
        layer_type = (
            "full_attention" if is_full_attention_layer(layer)
            else "linear_attention"
        )
        names.extend(layer_tensor_names(layer, layer_type).values())
    names.append(FINAL_NORM_NAME)
    if include_lm_head:
        names.append(LM_HEAD_NAME)
    return names


def parse_prompt_indices(value: str | None, count: int) -> list[int]:
    if count <= 0:
        raise ValueError("prompt count must be positive")
    if value is None:
        return list(range(count))
    try:
        indices = sorted({int(piece.strip()) for piece in value.split(",") if piece.strip()})
    except ValueError as exc:
        raise ValueError("prompt indices must be comma-separated integers") from exc
    if not indices:
        raise ValueError("prompt indices cannot be empty")
    if indices[0] < 0 or indices[-1] >= count:
        raise ValueError(f"prompt index outside range [0, {count})")
    return indices


def linear_kmajor(weight):
    """Convert one BF16 Hugging Face Linear [out,in] weight to [in,out]."""

    import torch

    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("linear checkpoint weight must be rank-2 BF16")
    return weight.t().contiguous()


def shard_axis(tensor, *, axis: int, tp_degree: int, tp_rank: int):
    """Take one contiguous TP partition before any K-major conversion."""

    if tp_degree < 1 or not 0 <= tp_rank < tp_degree:
        raise ValueError("TP rank must be within the positive TP degree")
    if not 0 <= axis < tensor.ndim:
        raise ValueError("TP shard axis is outside the tensor rank")
    width = tensor.shape[axis]
    if width % tp_degree:
        raise ValueError(f"axis width {width} is not divisible by TP degree {tp_degree}")
    return tensor.narrow(axis, tp_rank * (width // tp_degree),
                         width // tp_degree).contiguous()


def qwen_rms_scale(centered_weight):
    """Materialize Qwen3.6's zero-centered RMSNorm parameter as a BF16 scale."""

    import torch

    if centered_weight.dtype != torch.bfloat16 or centered_weight.ndim != 1:
        raise ValueError("Qwen RMSNorm checkpoint weight must be rank-1 BF16")
    return (centered_weight.float() + 1.0).to(torch.bfloat16).contiguous()


def layout_fa_q_gate(weight, *, num_heads: int = 24, head_dim: int = 256,
                     tp_degree: int = 1, tp_rank: int = 0):
    """Deinterleave HF per-head [q,gate] rows into TAPID [all-q,all-gate]."""

    import torch

    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("full-attention q_proj weight must be rank-2 BF16")
    if tuple(weight.shape[:1]) != (num_heads * head_dim * 2,):
        raise ValueError(
            "full-attention q_proj output width does not match heads/head_dim"
        )
    if tp_degree < 1:
        raise ValueError("TP degree must be positive")
    if num_heads % tp_degree:
        raise ValueError("FA head count must be divisible by TP degree")
    weight = shard_axis(weight, axis=0, tp_degree=tp_degree, tp_rank=tp_rank)
    num_heads //= tp_degree
    heads = weight.reshape(num_heads, 2, head_dim, weight.shape[1])
    q_then_gate = torch.cat((heads[:, 0], heads[:, 1]), dim=0)
    return q_then_gate.reshape(num_heads * head_dim * 2, weight.shape[1]).t().contiguous()


def shard_gdn_projections(qkv, z, b, a, conv, *, tp_degree: int,
                          tp_rank: int, nk: int = 16, dk: int = 128,
                          nv: int = 48, dv: int = 128):
    """Shard each HF GDN head segment while preserving its q/k/v grouping."""

    import torch

    if tp_degree < 1:
        raise ValueError("TP degree must be positive")
    if nv != 3 * nk or nk % tp_degree or nv % tp_degree:
        raise ValueError("GDN k/v head groups must be divisible by TP degree")
    q_width = k_width = nk * dk
    v_width = nv * dv
    if qkv.shape[0] != q_width + k_width + v_width or conv.shape[0] != qkv.shape[0]:
        raise ValueError("GDN qkv and conv channels do not match head dimensions")
    if z.shape[0] != v_width or b.shape[0] != nv or a.shape[0] != nv:
        raise ValueError("GDN z/b/a channels do not match value heads")
    bounds = (0, q_width, q_width + k_width, q_width + k_width + v_width)

    def segmented(tensor):
        return torch.cat([
            shard_axis(tensor[bounds[i]:bounds[i + 1]], axis=0,
                       tp_degree=tp_degree, tp_rank=tp_rank)
            for i in range(3)
        ], dim=0).contiguous()

    return (
        segmented(qkv),
        shard_axis(z, axis=0, tp_degree=tp_degree, tp_rank=tp_rank),
        shard_axis(b, axis=0, tp_degree=tp_degree, tp_rank=tp_rank),
        shard_axis(a, axis=0, tp_degree=tp_degree, tp_rank=tp_rank),
        segmented(conv),
    )


def layout_gdn_projections(qkv, z, b, a, conv) -> dict[str, object]:
    """Convert HF GDN projection/Conv1d layouts to TAPID K-major layouts."""

    import torch

    tensors = (qkv, z, b, a, conv)
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors):
        raise ValueError("GDN checkpoint tensors must all use BF16 storage")
    if qkv.ndim != 2 or z.ndim != 2 or b.ndim != 2 or a.ndim != 2:
        raise ValueError("GDN projection weights must be rank-2")
    if conv.ndim != 3 or conv.shape[1] != 1:
        raise ValueError("GDN grouped Conv1d weight must have shape [channels,1,width]")
    input_widths = {qkv.shape[1], z.shape[1], b.shape[1], a.shape[1]}
    if len(input_widths) != 1:
        raise ValueError("GDN projection input widths disagree")
    return {
        "qkvz": torch.cat((qkv.t(), z.t()), dim=1).contiguous(),
        "ba": torch.cat((b.t(), a.t()), dim=1).contiguous(),
        "conv": conv[:, 0, :].contiguous(),
    }


def production_pipeline(abi, *, include_final_norm: bool = True,
                        output_head: bool = False, embed_entry: bool = False):
    """Build the folded production-width 64-layer text-prefill program.

    output_head=True ends the program on the 3-stage head SOP (final norm,
    chunked lm_head, argmax) instead of the bare final-norm node.
    embed_entry=True (issue #190 review 1.3) prepends the Embed SOP: the
    program consumes [T, 1] F32 token ids and gathers the vocabulary rows
    itself — the host no longer uploads a [T, hidden] F32 prefill.
    """

    from tapid.bench.pipeline import Node, Pipeline, Repeat

    group = (
        Node("qwen27b_gdn", 0, delta=0, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=0, marks=TP_PARTIAL_MARK),
        Node("qwen27b_gdn", 0, delta=1, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=1, marks=TP_PARTIAL_MARK),
        Node("qwen27b_gdn", 0, delta=2, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=2, marks=TP_PARTIAL_MARK),
        Node("qwen27b_fa", 0, delta=3, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=3, marks=TP_PARTIAL_MARK),
    )
    nodes = []
    if embed_entry:
        nodes.append(Node("qwen27b_embed", 0))
    nodes.append(Repeat(group, count=15, stride=4, base=0))
    for layer in range(60, 64):
        mixer = "qwen27b_fa" if is_full_attention_layer(layer) else "qwen27b_gdn"
        nodes.extend((Node(mixer, layer, marks=TP_PARTIAL_MARK),
                      Node("qwen27b_mlp", layer, marks=TP_PARTIAL_MARK)))
    if include_final_norm:
        nodes.append(Node(
            "qwen27b_head" if output_head else "qwen27b_final_norm", 63))
    return Pipeline(nodes, abi)


def production_pp_2card_pipeline(abi):
    """Build the full 32+32 decoder pipeline with one GPU0->GPU1 hop."""

    from tapid.bench.pipeline import Node, Pipeline, Repeat

    group = (
        Node("qwen27b_gdn", 0, delta=0),
        Node("qwen27b_mlp", 0, delta=0),
        Node("qwen27b_gdn", 0, delta=1),
        Node("qwen27b_mlp", 0, delta=1),
        Node("qwen27b_gdn", 0, delta=2),
        Node("qwen27b_mlp", 0, delta=2),
        Node("qwen27b_fa", 0, delta=3),
        Node("qwen27b_mlp", 0, delta=3),
    )
    return Pipeline(
        (
            Repeat(group, count=8, stride=4, base=0),
            Node("qwen27b_route_to_dev1", 31),
            Repeat(group, count=8, stride=4, base=32),
            Node("qwen27b_final_norm", 63),
        ),
        abi,
    )


def production_prefix_pipeline(abi, *, steps: int):
    """Build a folded diagnostic prefix of the 128 decoder nodes."""

    from tapid.bench.pipeline import Node, Pipeline, Repeat

    if not 1 <= steps <= 128:
        raise ValueError("diagnostic prefix steps must be in [1, 128]")
    group = (
        Node("qwen27b_gdn", 0, delta=0, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=0, marks=TP_PARTIAL_MARK),
        Node("qwen27b_gdn", 0, delta=1, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=1, marks=TP_PARTIAL_MARK),
        Node("qwen27b_gdn", 0, delta=2, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=2, marks=TP_PARTIAL_MARK),
        Node("qwen27b_fa", 0, delta=3, marks=TP_PARTIAL_MARK),
        Node("qwen27b_mlp", 0, delta=3, marks=TP_PARTIAL_MARK),
    )
    complete_layers, mixer_tail = divmod(steps, 2)
    complete_groups, layer_tail = divmod(complete_layers, 4)
    if complete_groups and layer_tail == 0 and mixer_tail == 0:
        complete_groups -= 1
        layer_tail = 4
    nodes = []
    if complete_groups:
        nodes.append(Repeat(group, count=complete_groups, stride=4, base=0))
    first_tail_layer = complete_groups * 4
    for layer in range(first_tail_layer, first_tail_layer + layer_tail):
        mixer = "qwen27b_fa" if is_full_attention_layer(layer) else "qwen27b_gdn"
        nodes.extend((Node(mixer, layer, marks=TP_PARTIAL_MARK),
                      Node("qwen27b_mlp", layer, marks=TP_PARTIAL_MARK)))
    if mixer_tail:
        layer = complete_layers
        mixer = "qwen27b_fa" if is_full_attention_layer(layer) else "qwen27b_gdn"
        nodes.append(Node(mixer, layer, marks=TP_PARTIAL_MARK))
    return Pipeline(nodes, abi)


def save_tensor_artifact(path, tensors: dict[str, object], *, schema: str = REFERENCE_ARTIFACT_SCHEMA):
    """Save CPU contiguous tensors with a required artifact schema tag."""

    from pathlib import Path

    from safetensors.torch import save_file

    destination = Path(path)
    checked = {}
    for name, tensor in tensors.items():
        if getattr(tensor, "device", None) is None or tensor.device.type != "cpu":
            raise ValueError(f"artifact tensor {name} must be on CPU")
        if not tensor.is_contiguous():
            raise ValueError(f"artifact tensor {name} must be contiguous")
        checked[name] = tensor
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(checked, str(destination), metadata={"schema": schema})


def _load_schema_artifact(path, schema: str) -> dict[str, object]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("schema") != schema:
            raise ValueError(
                f"artifact schema {metadata.get('schema')!r}, expected {schema!r}"
            )
        return {name: handle.get_tensor(name) for name in handle.keys()}


def load_reference_artifact(path, *, expected_tokens: int) -> dict[str, object]:
    """Load and validate one Transformers capture artifact."""

    import torch

    tensors = _load_schema_artifact(path, REFERENCE_ARTIFACT_SCHEMA)
    required = {"input_ids", "embedding", "decoder_output", "lm_head_input"}
    if not required.issubset(tensors):
        raise ValueError(
            f"reference artifact keys {sorted(tensors)}, missing "
            f"{sorted(required - set(tensors))}"
        )
    import re

    # Optional output-head references (qwen36_prefill_reference.py captures
    # them from the fp32 HF logits): per-row argmax token id and max logit.
    head_keys = {"argmax_ids", "max_logit"}
    extras = set(tensors) - required - head_keys
    invalid = [
        name for name in extras
        if re.fullmatch(r"layer_(?:[0-5][0-9]|6[0-3])_(?:mixer_)?output", name)
        is None
    ]
    if invalid:
        raise ValueError(f"unexpected reference artifact keys: {sorted(invalid)}")
    ids = tensors["input_ids"]
    if ids.dtype != torch.int64 or tuple(ids.shape) != (1, expected_tokens):
        raise ValueError(
            f"input_ids token shape/dtype {tuple(ids.shape)}/{ids.dtype}, "
            f"expected (1, {expected_tokens})/int64"
        )
    head_ids = tensors.get("argmax_ids")
    if head_ids is not None and (
        head_ids.dtype != torch.int64
        or tuple(head_ids.shape) != (expected_tokens,)
    ):
        raise ValueError(
            f"argmax_ids shape/dtype {tuple(head_ids.shape)}/{head_ids.dtype}, "
            f"expected ({expected_tokens},)/int64"
        )
    head_max = tensors.get("max_logit")
    if head_max is not None and (
        head_max.dtype != torch.float32
        or tuple(head_max.shape) != (expected_tokens, 1)
    ):
        raise ValueError(
            f"max_logit shape/dtype {tuple(head_max.shape)}/{head_max.dtype}, "
            f"expected ({expected_tokens}, 1)/float32"
        )
    for name in sorted(set(tensors) - {"input_ids", *head_keys}):
        tensor = tensors[name]
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != (
            expected_tokens,
            HIDDEN,
        ):
            raise ValueError(
                f"{name} token matrix {tuple(tensor.shape)}/{tensor.dtype}, "
                f"expected ({expected_tokens}, {HIDDEN})/float32"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")
    return tensors


def matrix_metrics(got, reference) -> dict[str, object]:
    """Compare same-shaped matrices using FP64 host accumulation."""

    import torch

    if tuple(got.shape) != tuple(reference.shape) or got.ndim != 2:
        raise ValueError(
            f"matrix shapes must match and be rank-2, got {tuple(got.shape)} "
            f"and {tuple(reference.shape)}"
        )
    a = got.detach().to(device="cpu", dtype=torch.float64)
    b = reference.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError("comparison matrices must contain only finite values")
    error = a - b
    absolute = error.abs()
    flat_worst = int(absolute.reshape(-1).argmax())
    cols = int(a.shape[1])
    rms_error = float(error.square().mean().sqrt())
    rms_reference = float(b.square().mean().sqrt())
    max_reference = float(b.abs().max())
    norm_product = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    cosine = float(torch.dot(a.reshape(-1), b.reshape(-1))) / norm_product \
        if norm_product else 1.0 if bool(torch.equal(a, b)) else 0.0
    return {
        "max_abs": float(absolute.max()),
        "mean_abs": float(absolute.mean()),
        "rmse": rms_error,
        "rel_max": float(absolute.max()) / max_reference if max_reference else 0.0,
        "rel_rms": rms_error / rms_reference if rms_reference else 0.0,
        "cosine_similarity": cosine,
        "worst_coordinate": [flat_worst // cols, flat_worst % cols],
    }


def validate_manifest_pair(reference: dict, tapid: dict) -> None:
    for key in ("model_id", "revision", "index_sha256", "prompts_sha256"):
        if key not in reference or key not in tapid:
            raise ValueError(f"manifest missing provenance key {key}")
        if reference[key] != tapid[key]:
            raise ValueError(
                f"manifest {key} mismatch: {reference[key]!r} != {tapid[key]!r}"
            )


def aggregate_metrics(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    import statistics

    if not rows:
        raise ValueError("cannot aggregate zero metric rows")
    keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[key] = {
            "mean": float(statistics.fmean(values)),
            "median": float(statistics.median(values)),
            "max": float(max(values)),
        }
    return result
