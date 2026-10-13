"""Qwen3.5-122B-A10B (MoE) four-layer fixture loader and EP pipeline (issue #188).

This is the loader half of E8: it turns the Hugging Face checkpoint's first four
decoder layers (3 x linear_attention + 1 x full_attention) into the TAPID weight
vocabulary — a ``LoadedModel`` with a DenseWeight bundle and an expert-weight
bundle per logical device — and builds the logical pipeline whose router/expert
nodes carry the EP_DISPATCH / EP_RETURN marks that LowerProgramInPlace lowers into
core_ep_dispatch / core_ep_return / core_ep_combine.

The dense and expert tensor layouts follow the model contract in
``models/model_assembly/qwen3_5_122b_moe/model_spec.cuh`` and the Qwen3.6 dense
loader conventions (``(1+w)`` RMSNorm scales, K-major dense GEMM matrices).
Every weight is widened BF16->exactly as-is; norms are materialized by the loader
because the device bodies consume only the effective scale. The zero-centered
RMSNorm scale is kept FP32 (``float(w) + 1``) to match HF's exact widening, while
the other dense/expert matrices stay BF16.

Idiom (matching the existing real-weight scripts):
    import torch, safetensors
    from models.model_assembly.qwen3_5_122b_moe import loader
    raw = loader.load_raw(checkpoint)          # {checkpoint_key: cpu/ cuda tensor}
    loaded = loader.build_loaded_model(raw, device="cuda:0")
    session.load_model(loader.ep_pipeline(abi), lambda _dep: loaded)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import OrderedDict
from typing import Mapping, Sequence

from tapid.bench.session import DenseWeight, ExpertWeightBinding, LoadedModel

# ---- model contract constants (mirror model_spec.cuh) ---------------------
HIDDEN = 3072
NUM_LAYERS = 4
FULL_NUM_LAYERS = 48
NUM_EXPERTS = 256
TOPK = 8
MOE_INTERMEDIATE = 1024
SHARED_INTERMEDIATE = 1024
SHARED_EXPERT_ID = NUM_EXPERTS

# GDN (linear_attention)
GDN_N_K_HEADS = 16
GDN_N_V_HEADS = 64
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4
# FA (full_attention)
FA_N_Q_HEADS = 32
FA_N_KV_HEADS = 2
FA_HEAD_DIM = 256

# ---- DenseWeight role ids (mirror qwen35_122b::role) ----------------------
ROLE_ATTN_Q = 0
ROLE_ATTN_K = 1
ROLE_ATTN_V = 2
ROLE_ATTN_O = 3
ROLE_NORM_SCALE = 10
ROLE_GDN_NORM_SCALE = 12
ROLE_GDN_INPUT_QKVZ = 13
ROLE_GDN_INPUT_BA = 14
ROLE_GDN_CONV = 15
ROLE_GDN_A_LOG = 16
ROLE_GDN_DT_BIAS = 17
ROLE_GDN_GATE_NORM = 18
ROLE_GDN_OUT = 19
ROLE_ATTN_Q_NORM = 20
ROLE_ATTN_K_NORM = 21
ROLE_ROUTER_POST_NORM_SCALE = 22
ROLE_ROUTER_WEIGHT = 23
ROLE_SHARED_GATE_WEIGHT = 24

# ---- Step flags for the EP marks (parallel_strategies.cuh) ----------------
EP_DISPATCH_MARK = 0x10
EP_RETURN_MARK = 0x20

MODEL_PREFIX = "model.language_model."
CONFIG_FILENAME = "config.json"
INDEX_FILENAME = "model.safetensors.index.json"
FINAL_NORM_NAME = "model.language_model.norm.weight"
EMBED_NAME = "model.language_model.embed_tokens.weight"

EXPECTED_LAYER_TYPES = ("linear_attention", "linear_attention",
                        "linear_attention", "full_attention")


def is_full_attention_layer(layer: int) -> bool:
    if not 0 <= layer < FULL_NUM_LAYERS:
        raise ValueError(f"layer must be in [0, {FULL_NUM_LAYERS}), got {layer}")
    return EXPECTED_LAYER_TYPES[layer % 4] == "full_attention"


def layer_type(layer: int) -> str:
    return EXPECTED_LAYER_TYPES[layer % 4]


def tensor_names(layer: int) -> dict[str, str]:
    """Exact official-checkpoint names for one decoder layer and the shared MoE
    blocks (router and shared expert) plus the GDN/FA mixer."""

    prefix = f"{MODEL_PREFIX}layers.{layer}"
    names = {
        "input_norm": f"{prefix}.input_layernorm.weight",
        "post_norm": f"{prefix}.post_attention_layernorm.weight",
        "router": f"{prefix}.mlp.gate.weight",
        "shared_gate": f"{prefix}.mlp.shared_expert_gate.weight",
        "shared_gate_proj": f"{prefix}.mlp.shared_expert.gate_proj.weight",
        "shared_up_proj": f"{prefix}.mlp.shared_expert.up_proj.weight",
        "shared_down_proj": f"{prefix}.mlp.shared_expert.down_proj.weight",
        "experts_gate_up": f"{prefix}.mlp.experts.gate_up_proj",
        "experts_down": f"{prefix}.mlp.experts.down_proj",
    }
    if layer_type(layer) == "linear_attention":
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


def required_tensor_names(num_layers=NUM_LAYERS) -> list[str]:
    names = [EMBED_NAME, FINAL_NORM_NAME]
    for layer in range(num_layers):
        names.extend(tensor_names(layer).values())
    return names


# ---- layout helpers -------------------------------------------------------

def qwen_rms_scale(centered_weight):
    """Materialize Qwen3.5's zero-centered RMSNorm parameter as an FP32 scale
    ``(1 + w)``.

    The checkpoint stores the zero-centered weight as BF16, but HF runs the
    RMSNorm with its checkpoint weights widened BF16->FP32 exactly; the effective
    scale is therefore ``float(w) + 1.0`` computed and consumed in FP32. Rounding
    ``(1 + w)`` back to BF16 loses the mantissa bits whenever ``1 + w`` is not
    BF16-representable, which diverges from the golden FP32 reference.

    Only the RMSNorm family (input/post-attn/q-norm/k-norm/final) is
    zero-centered; the gated per-head norm is NOT and must stay raw BF16."""

    import torch

    if centered_weight.ndim != 1 or centered_weight.dtype != torch.bfloat16:
        raise ValueError("Qwen3.5 RMSNorm checkpoint weight must be rank-1 BF16")
    return (centered_weight.float() + 1.0).contiguous()


def linear_kmajor(weight):
    """Convert one BF16 HF Linear [out, in] weight to [in, out] (K-major)."""

    import torch

    if weight.ndim != 2:
        raise ValueError("linear checkpoint weight must be rank-2")
    return weight.t().contiguous()


def layout_fa_q_gate(weight):
    """Deinterleave HF per-head [q, gate] rows into TAPID [all-q, all-gate] then
    K-major. Qwen3.5 q_proj stores, per head, [q (head_dim) | gate (head_dim)]."""

    import torch

    if weight.ndim != 2 or tuple(weight.shape[:1]) != (FA_N_Q_HEADS * FA_HEAD_DIM * 2,):
        raise ValueError("full-attention q_proj output width does not match heads/head_dim")
    heads = weight.reshape(FA_N_Q_HEADS, 2, FA_HEAD_DIM, weight.shape[1])
    q_then_gate = torch.cat((heads[:, 0], heads[:, 1]), dim=0)
    return q_then_gate.reshape(FA_N_Q_HEADS * FA_HEAD_DIM * 2, weight.shape[1]).t().contiguous()


def layout_gdn_projections(qkv, z, b, a, conv):
    """Convert HF GDN projection/Conv1d layouts to TAPID K-major layouts."""

    import torch

    if conv.ndim != 3 or conv.shape[1] != 1:
        raise ValueError("GDN grouped Conv1d weight must have shape [channels,1,width]")
    return {
        "qkvz": torch.cat((qkv.t(), z.t()), dim=1).contiguous(),
        "ba": torch.cat((b.t(), a.t()), dim=1).contiguous(),
        "conv": conv[:, 0, :].contiguous(),
    }


# ---- DenseWeight / expert binding builders ---------------------------------

def build_dense_weights(raw: Mapping[str, object], *, num_layers=NUM_LAYERS,
                        layers=None, include_final=True) -> list[DenseWeight]:
    """Build the single-device DenseWeight bundle for the four fixture layers
    plus the final norm."""

    weights: list[DenseWeight] = []
    for layer in (range(num_layers) if layers is None else layers):
        names = tensor_names(layer)
        if layer_type(layer) == "linear_attention":
            proj = layout_gdn_projections(
                raw[names["in_proj_qkv"]], raw[names["in_proj_z"]],
                raw[names["in_proj_b"]], raw[names["in_proj_a"]],
                raw[names["conv"]],
            )
            weights.extend((
                DenseWeight(layer, ROLE_GDN_NORM_SCALE,
                            qwen_rms_scale(raw[names["input_norm"]])),
                DenseWeight(layer, ROLE_GDN_INPUT_QKVZ, proj["qkvz"]),
                DenseWeight(layer, ROLE_GDN_INPUT_BA, proj["ba"]),
                DenseWeight(layer, ROLE_GDN_CONV, proj["conv"]),
                DenseWeight(layer, ROLE_GDN_A_LOG, raw[names["a_log"]].contiguous()),
                DenseWeight(layer, ROLE_GDN_DT_BIAS, raw[names["dt_bias"]].contiguous()),
                DenseWeight(layer, ROLE_GDN_GATE_NORM, raw[names["gate_norm"]].contiguous()),
                DenseWeight(layer, ROLE_GDN_OUT, linear_kmajor(raw[names["gdn_out"]])),
            ))
        else:
            weights.extend((
                DenseWeight(layer, ROLE_NORM_SCALE,
                            qwen_rms_scale(raw[names["input_norm"]])),
                DenseWeight(layer, ROLE_ATTN_Q, layout_fa_q_gate(raw[names["attn_q"]])),
                DenseWeight(layer, ROLE_ATTN_K, linear_kmajor(raw[names["attn_k"]])),
                DenseWeight(layer, ROLE_ATTN_V, linear_kmajor(raw[names["attn_v"]])),
                DenseWeight(layer, ROLE_ATTN_Q_NORM,
                            qwen_rms_scale(raw[names["attn_q_norm"]])),
                DenseWeight(layer, ROLE_ATTN_K_NORM,
                            qwen_rms_scale(raw[names["attn_k_norm"]])),
                DenseWeight(layer, ROLE_ATTN_O, linear_kmajor(raw[names["attn_o"]])),
            ))
        # Router roles (every layer carries a router + shared expert).
        weights.extend((
            DenseWeight(layer, ROLE_ROUTER_POST_NORM_SCALE,
                        qwen_rms_scale(raw[names["post_norm"]])),
            DenseWeight(layer, ROLE_ROUTER_WEIGHT,
                        raw[names["router"]].contiguous()),
            DenseWeight(layer, ROLE_SHARED_GATE_WEIGHT,
                        raw[names["shared_gate"]].reshape(HIDDEN).contiguous()),
        ))
    if include_final:
        weights.append(DenseWeight(
            num_layers - 1, ROLE_GDN_NORM_SCALE, qwen_rms_scale(raw[FINAL_NORM_NAME]),
        ))
    keys = [(w.layer_idx, w.role) for w in weights]
    if len(keys) != len(set(keys)):
        raise ValueError("DenseWeight bundle contains duplicate (layer, role) keys")
    return weights


def expert_binding_keys(expert_ids=None, include_shared: bool = True, *, num_layers=NUM_LAYERS, layers=None) -> list[tuple[int, int]]:
    """The ``(layer, expert_id)`` keys ``build_expert_bindings`` emits, in order.

    Every routed expert in ``expert_ids`` (default 0..NUM_EXPERTS-1) followed by
    the shared expert (SHARED_EXPERT_ID == NUM_EXPERTS) for each layer when
    ``include_shared`` is set."""

    if expert_ids is None:
        expert_ids = range(NUM_EXPERTS)
    expert_ids = list(expert_ids)
    keys: list[tuple[int, int]] = []
    for layer in (range(num_layers) if layers is None else layers):
        keys.extend((layer, expert) for expert in expert_ids)
        if include_shared:
            keys.append((layer, SHARED_EXPERT_ID))
    return keys


def pack_gate_up(gate_proj, up_proj):
    """Pack an expert's separate gate/up projections into the ONE borrowed
    C-EP1 tensor the device GEMM bodies read.

    ResolveSegmentJobWeights derives wt[0] = table entry's gate_up pointer and
    wt[1] = gate_up + inner_K*cols elements (the packed-matrix footprint), then
    the GateUpSwiGLU body reads BOTH matrices with ``weight_stride ==
    intermediate``. That only works when the gate and up matrices are two
    contiguous ``[hidden, intermediate]`` K-major blocks: gate flat first, up
    flat second. A ``[hidden, 2*intermediate]`` side-by-side .t() would
    interleave the two per row and hand the GEMM the wrong columns, so this
    is ``cat(gate.t(), up.t(), dim=0)`` ([2*hidden, intermediate]), NOT
    ``cat(gate, up, 0).t()``."""

    import torch

    return torch.cat(
        (gate_proj.t().contiguous(), up_proj.t().contiguous()), dim=0
    ).contiguous()


def build_expert_bindings(raw: Mapping[str, object],
                          device: str = "cuda:0",
                          expert_ids=None,
                          include_shared: bool = True, *, num_layers=NUM_LAYERS,
                          layers=None) -> list[ExpertWeightBinding]:
    """Build the borrowed-CUDA expert weight pair per (layer, expert).

    ``expert_ids`` selects a routed-expert subset (default every routed expert);
    ``include_shared=False`` drops the shared expert (used by the multi-card
    sharder, which binds the shared expert only on mixer devices).

    gate_up = one contiguous tensor holding the K-major gate matrix
    ([hidden, intermediate]) followed by the K-major up matrix ([hidden,
    intermediate]), so wt[0]=gate and wt[1]=up resolve by a single
    ``hidden*intermediate`` element stride (see ``pack_gate_up``);
    down = down_proj[layer, e].t() ([intermediate, hidden] K-major). The shared
    expert (id 256) packs the separate gate/up projections the same way."""

    bindings: list[ExpertWeightBinding] = []
    for layer, expert in expert_binding_keys(expert_ids, include_shared, num_layers=num_layers, layers=layers):
        names = tensor_names(layer)
        if expert == SHARED_EXPERT_ID:
            gate_up = pack_gate_up(
                raw[names["shared_gate_proj"]], raw[names["shared_up_proj"]])
            down = linear_kmajor(raw[names["shared_down_proj"]])
        else:
            stacked = raw[names["experts_gate_up"]][expert]
            gate_up = pack_gate_up(
                stacked[:MOE_INTERMEDIATE], stacked[MOE_INTERMEDIATE:])
            down = linear_kmajor(raw[names["experts_down"]][expert])
        bindings.append(ExpertWeightBinding(
            layer, expert, gate_up.to(device), down.to(device)))
    return bindings


def build_loaded_model(raw: Mapping[str, object],
                       device: str = "cuda:0") -> LoadedModel:
    """Assemble the {dev0} all-local LoadedModel for the four-layer fixture.

    The dense bundle stays on host (bind_weights_from_host uploads it); the expert
    bundle is materialized on the logical device's GPU and borrowed by
    bind_expert_weights. ``{dev0}`` keeps all 256 routed experts plus the shared
    expert local, which needs 1,028 table slots and fits the 4,096-slot capacity."""

    return LoadedModel(
        dense={0: build_dense_weights(raw)},
        experts={0: build_expert_bindings(raw, device=device)},
    )


# ---- pipeline --------------------------------------------------------------

def ep_pipeline(abi, *, through_layer=None, stop="final_norm", num_layers=NUM_LAYERS):
    """The logical four-layer EP-marked pipeline, optionally truncated per layer.

    Full form (``through_layer=None``): three GDN layers fold into one Repeat;
    layer 3 (full attention) and the final norm are FLAT so the terminal flag
    lands on a single step. The router node of every layer carries EP_DISPATCH
    and the expert node carries EP_RETURN, so LowerProgramInPlace inserts the
    three core_ep_* steps around each.

    ``through_layer=N`` (0..NUM_LAYERS-1) with ``stop`` builds a prefix program
    for the G2.1 per-layer golden compare. The standard submit/fetch path only
    surfaces a terminal sink, so the prefix truncates the program at a node
    boundary whose sink output IS a reference tensor:

    * ``stop="moe"`` — layers 0..N-1 complete, then layer N's mixer, router
      (EP_DISPATCH) and expert (EP_RETURN). Lowering appends core_ep_return +
      core_ep_combine and moves the terminal flag onto the combine, whose
      weighted sum over the routed/shared contributions plus the weight-1 SELF
      residual is exactly the reference ``layer.N.residual_out``.
    * ``stop="mixer"`` — layers 0..N-1 complete, then only layer N's mixer as
      the terminal sink. Its output is the post-residual mixer result
      ``x_N + mixer_out_N`` (reference: the previous layer's ``residual_out``
      plus ``layer.N.mixer_out``; for N=0 the embedding), which localizes
      mixer-half errors separately from the EP half."""

    from tapid.bench.pipeline import Node, Pipeline, Repeat

    def mixer(layer):
        kind = ("qwen35_122b_fa_mixer" if layer_type(layer) == "full_attention"
                else "qwen35_122b_gdn_mixer")
        return Node(kind, layer, delta=0)

    def router(layer):
        return Node("qwen35_122b_router_topk", layer, delta=0,
                    marks=EP_DISPATCH_MARK)

    def expert(layer):
        return Node("qwen35_122b_moe_expert", layer, delta=0,
                    marks=EP_RETURN_MARK)

    if num_layers not in (NUM_LAYERS, FULL_NUM_LAYERS):
        raise ValueError("num_layers must be 4 or 48")
    if num_layers == FULL_NUM_LAYERS:
        if through_layer is not None or stop != "final_norm":
            raise ValueError("full48 currently requires a complete final-norm pipeline")
        from dataclasses import replace
        body = tuple(replace(n, delta=layer) for layer in range(4)
                     for n in (mixer(layer), router(layer), expert(layer)))
        return Pipeline([Repeat(body, count=12, stride=4, base=0),
                         Node("qwen35_122b_final_norm", 47)], abi)

    if through_layer is None:
        if stop != "final_norm":
            raise ValueError(f"stop={stop!r} only applies with through_layer")
        group = (mixer(0), router(0), expert(0))
        nodes: list = [Repeat(group, count=3, stride=1, base=0)]
        nodes.extend((mixer(3), router(3), expert(3),
                      Node("qwen35_122b_final_norm", 3)))
        return Pipeline(nodes, abi)

    if stop not in ("mixer", "moe"):
        raise ValueError(f"stop must be 'mixer' or 'moe', got {stop!r}")
    if not isinstance(through_layer, int) or not 0 <= through_layer < NUM_LAYERS:
        raise ValueError(
            f"through_layer must be an int in 0..{NUM_LAYERS - 1}, "
            f"got {through_layer!r}")
    nodes = []
    if through_layer > 0:
        # Layers 0..N-1 are complete GDN groups (N <= 3 keeps them below the
        # full-attention layer), folded exactly like the full pipeline.
        group = (mixer(0), router(0), expert(0))
        nodes.append(Repeat(group, count=through_layer, stride=1, base=0))
    if stop == "mixer":
        nodes.append(mixer(through_layer))
    else:
        nodes.extend((mixer(through_layer), router(through_layer),
                      expert(through_layer)))
    return Pipeline(nodes, abi)


# ---- checkpoint I/O --------------------------------------------------------

def load_raw(checkpoint: Path, *, device: str | None = None, num_layers=NUM_LAYERS):
    """Load exactly the fixture tensors (dense + experts) from the checkpoint.

    Dense tensors are returned on CPU; if `device` is a CUDA string and the expert
    tensors are requested move them there (building the K-major expert pairs happens
    in build_expert_bindings). Returns {checkpoint_key: tensor}."""

    import json

    import torch
    from safetensors import safe_open

    index_path = checkpoint / INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint needs {INDEX_FILENAME}: {checkpoint}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    names = required_tensor_names(num_layers)
    missing = [n for n in names if n not in weight_map]
    if missing:
        raise ValueError(f"checkpoint index is missing {len(missing)} tensors: {missing[:8]}")

    by_shard: dict[str, list[str]] = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)

    raw: dict[str, object] = {}
    for shard, shard_names in sorted(by_shard.items()):
        path = checkpoint / shard
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            absent = [n for n in shard_names if n not in available]
            if absent:
                raise ValueError(f"{shard} is missing indexed tensors: {absent[:8]}")
            for name in shard_names:
                tensor = handle.get_tensor(name)
                target = device if device is not None and device.startswith("cuda") else "cpu"
                raw[name] = tensor.to(target)
    return raw


def validate_shapes(raw: Mapping[str, object], *, num_layers=NUM_LAYERS) -> list[str]:
    """Check every loaded tensor's shape against the model contract; returns the
    names of any mismatch (empty == pass)."""

    import torch

    problems: list[str] = []
    def check(name: str, shape: tuple[int, ...]):
        t = raw.get(name)
        if t is None or tuple(t.shape) != shape:
            problems.append(f"{name} expected {shape}, got "
                            f"{None if t is None else tuple(t.shape)}")

    check(EMBED_NAME, (248320, HIDDEN))
    check(FINAL_NORM_NAME, (HIDDEN,))
    for layer in range(num_layers):
        names = tensor_names(layer)
        check(names["input_norm"], (HIDDEN,))
        check(names["post_norm"], (HIDDEN,))
        check(names["router"], (NUM_EXPERTS, HIDDEN))
        check(names["shared_gate"], (1, HIDDEN))
        check(names["shared_gate_proj"], (SHARED_INTERMEDIATE, HIDDEN))
        check(names["shared_up_proj"], (SHARED_INTERMEDIATE, HIDDEN))
        check(names["shared_down_proj"], (HIDDEN, SHARED_INTERMEDIATE))
        check(names["experts_gate_up"], (NUM_EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN))
        check(names["experts_down"], (NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE))
        if layer_type(layer) == "linear_attention":
            check(names["in_proj_qkv"], (GDN_N_K_HEADS * GDN_HEAD_DIM * 2 +
                                         GDN_N_V_HEADS * GDN_HEAD_DIM, HIDDEN))
            check(names["in_proj_z"], (GDN_N_V_HEADS * GDN_HEAD_DIM, HIDDEN))
            check(names["in_proj_b"], (GDN_N_V_HEADS, HIDDEN))
            check(names["in_proj_a"], (GDN_N_V_HEADS, HIDDEN))
            check(names["conv"], (GDN_N_K_HEADS * GDN_HEAD_DIM * 2 +
                                  GDN_N_V_HEADS * GDN_HEAD_DIM, 1, GDN_CONV_KERNEL))
            check(names["a_log"], (GDN_N_V_HEADS,))
            check(names["dt_bias"], (GDN_N_V_HEADS,))
            check(names["gate_norm"], (GDN_HEAD_DIM,))
            check(names["gdn_out"], (HIDDEN, GDN_N_V_HEADS * GDN_HEAD_DIM))
        else:
            check(names["attn_q"], (FA_N_Q_HEADS * FA_HEAD_DIM * 2, HIDDEN))
            check(names["attn_k"], (FA_N_KV_HEADS * FA_HEAD_DIM, HIDDEN))
            check(names["attn_v"], (FA_N_KV_HEADS * FA_HEAD_DIM, HIDDEN))
            check(names["attn_o"], (HIDDEN, FA_N_Q_HEADS * FA_HEAD_DIM))
            check(names["attn_q_norm"], (FA_HEAD_DIM,))
            check(names["attn_k_norm"], (FA_HEAD_DIM,))
    return problems


def _cmd_check_only(checkpoint: Path) -> int:
    import json

    raw = load_raw(checkpoint)
    _ = json.loads((checkpoint / INDEX_FILENAME).read_text(encoding="utf-8"))
    problems = validate_shapes(raw)
    if problems:
        print("SHAPE PROBLEMS:")
        for p in problems:
            print("  " + p)
        return 1
    dense = build_dense_weights(raw)
    print(f"check-only OK: {len(dense)} dense tensors, "
          f"{NUM_LAYERS * (NUM_EXPERTS + 1)} expert pairs selected")
    return 0

def stream_loaded_model(checkpoint: Path, gpu_ids, *, num_layers=48):
    """EP checkpoint loading with one layer mapped on the host at a time.

    Each expert is packed on the host and uploaded to its owning GPU. No
    full-model staging tensor is allocated on any GPU. FP32 norm scales are kept.
    """
    import json
    from safetensors import safe_open
    from .placement import shard_routed_experts
    if (not 1 <= len(gpu_ids) <= 8 or len(set(gpu_ids)) != len(gpu_ids) or
            any(gpu < 0 for gpu in gpu_ids) or num_layers not in (4, 48)):
        raise ValueError("stream_loaded_model needs 1..8 distinct GPUs and 4 or 48 layers")
    weight_map = json.loads((checkpoint / INDEX_FILENAME).read_text())["weight_map"]
    shards = shard_routed_experts(NUM_EXPERTS, range(len(gpu_ids)))
    dense, experts = [], {d: [] for d in range(len(gpu_ids))}
    for layer in range(num_layers):
        raw = {}
        for name in tensor_names(layer).values():
            with safe_open(str(checkpoint / weight_map[name]), framework="pt", device="cpu") as f:
                raw[name] = f.get_tensor(name)
        dense.extend(build_dense_weights(raw, num_layers=num_layers,
                                         layers=[layer], include_final=False))
        for d, beg, end in shards:
            gpu = gpu_ids[d]
            experts[d].extend(build_expert_bindings(raw, device=f"cuda:{gpu}",
                expert_ids=range(beg, end), include_shared=True,
                num_layers=num_layers, layers=[layer]))
        del raw
    with safe_open(str(checkpoint / weight_map[FINAL_NORM_NAME]), framework="pt", device="cpu") as f:
        norm = qwen_rms_scale(f.get_tensor(FINAL_NORM_NAME))
    dense.append(DenseWeight(num_layers-1, ROLE_GDN_NORM_SCALE, norm))
    return LoadedModel(dense={d: dense for d in range(len(gpu_ids))}, experts=experts)
