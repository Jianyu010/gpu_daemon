"""Reference dump harness for Phase 5b text-prefill checks.

The harness is intentionally small: callers supply model-specific hook points,
and this module owns stable dump names plus capture/validation mechanics.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass, asdict
from typing import Iterable, Mapping, MutableMapping, Optional, Sequence

import torch


# ---------------------------------------------------------------------------
# Dump schemas.
#
# A schema is (global_prefix_names, per_layer_names_by_layer_type, global_suffix
# _names). Per-layer names carry the ".N." placeholder that
# `required_dump_names_for_layers` expands.
#
# MOE_*  — the original Phase 5b schema (Qwen3.6-35B-A3B, homogeneous MoE layer).
# DENSE_* — Qwen3.6-27B: dense MLP, no router/experts, and TWO layer types
#           (linear_attention / full_attention) with different mixer internals.
# ---------------------------------------------------------------------------

MOE_GLOBAL_PREFIX = ("embed_out",)
MOE_PER_LAYER = (
    "layer.N.pre_norm_out",
    "layer.N.mixer_out",
    "layer.N.router_logits",
    "layer.N.router_topk_ids",
    "layer.N.router_topk_weights",
    "layer.N.expert_out",
    "layer.N.recombine_out",
    "layer.N.residual_out",
)
MOE_GLOBAL_SUFFIX = ("final_norm_out", "head_logits")

# Backwards compatibility: the flat tuple the Step 0 gate pins.
REQUIRED_DUMP_NAMES = MOE_GLOBAL_PREFIX + MOE_PER_LAYER + MOE_GLOBAL_SUFFIX


DENSE_GLOBAL_PREFIX = ("embed_out",)

# Common to every dense layer, both mixer types. Ordered along the forward pass.
#   input_norm_out    -> RMSNorm(x)
#   mixer_out         -> attention / GDN output, PRE-residual
#   attn_residual_out -> x + mixer_out
#   post_attn_norm_out-> RMSNorm(attn_residual_out)
#   mlp_out           -> SwiGLU MLP output, PRE-residual
#   mlp_residual_out  -> attn_residual_out + mlp_out   (== the layer output)
DENSE_PER_LAYER_COMMON = (
    "layer.N.input_norm_out",
    "layer.N.mixer_out",
    "layer.N.attn_residual_out",
    "layer.N.post_attn_norm_out",
    "layer.N.mlp_out",
    "layer.N.mlp_residual_out",
)

# Gated DeltaNet internals. These exist ONLY on linear_attention layers and are
# the bisection points for the highest-risk kernel in the port: without them a
# wrong `mixer_out` gives no information about WHICH stage diverged.
DENSE_PER_LAYER_LINEAR_EXTRA = (
    "layer.N.gdn_conv_out",
    "layer.N.gdn_scan_out",
    "layer.N.gdn_gate_out",
)

# Full-attention internals. Same rationale: partial RoPE and the sigmoid output
# gate are both easy to get subtly wrong and invisible in `mixer_out` alone.
DENSE_PER_LAYER_FULL_EXTRA = (
    "layer.N.attn_qk_norm_out",
    "layer.N.attn_rope_out",
    "layer.N.attn_probs_out",
    "layer.N.attn_gate_out",
)

DENSE_GLOBAL_SUFFIX = ("final_norm_out", "head_logits")

LAYER_TYPE_LINEAR = "linear_attention"
LAYER_TYPE_FULL = "full_attention"


@dataclass(frozen=True)
class HookSpec:
    """One reference dump hook.

    `module_path` is resolved with `torch.nn.Module.get_submodule`. If a module
    returns a tuple/list, `output_index` selects the tensor to capture.
    """

    module_path: str
    output_index: Optional[int] = None


def _select_output(output, spec: HookSpec):
    if spec.output_index is None:
        return output
    if not isinstance(output, (tuple, list)):
        raise TypeError(f"{spec.module_path} did not return a tuple/list")
    return output[spec.output_index]


def _to_cpu_tensor(value, dump_name: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{dump_name} hook produced {type(value).__name__}, not Tensor")
    return value.detach().cpu().clone()


def collect_reference_dumps(
    model: torch.nn.Module,
    *,
    forward_args: Sequence[object] = (),
    forward_kwargs: Optional[Mapping[str, object]] = None,
    hook_points: Mapping[str, HookSpec],
) -> "OrderedDict[str, torch.Tensor]":
    """Run one forward pass and return named CPU tensor dumps in hook order."""

    forward_kwargs = forward_kwargs or {}
    dumps: MutableMapping[str, torch.Tensor] = OrderedDict()
    handles = []

    for dump_name, spec in hook_points.items():
        module = model.get_submodule(spec.module_path)

        def hook(_module, _inputs, output, *, name=dump_name, hook_spec=spec):
            dumps[name] = _to_cpu_tensor(_select_output(output, hook_spec), name)

        handles.append(module.register_forward_hook(hook))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(*forward_args, **forward_kwargs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    missing = [name for name in hook_points if name not in dumps]
    if missing:
        raise ValueError("missing reference dumps: " + ", ".join(missing))
    return OrderedDict((name, dumps[name]) for name in hook_points)


def required_dump_names_for_layers(n_layers: int) -> Iterable[str]:
    for name in REQUIRED_DUMP_NAMES:
        if ".N." in name:
            for layer_idx in range(n_layers):
                yield name.replace(".N.", f".{layer_idx}.")
        else:
            yield name


def validate_dump_schema(dumps: Mapping[str, torch.Tensor], *, n_layers: int) -> None:
    """Raise if any Step 0 required dump name is absent."""

    missing = [name for name in required_dump_names_for_layers(n_layers) if name not in dumps]
    if missing:
        raise ValueError("missing reference dumps: " + ", ".join(missing))


# ---------------------------------------------------------------------------
# Dense (Qwen3.6-27B) schema expansion.
#
# Unlike the MoE schema, the dense model is heterogeneous: `layer_types` selects
# which per-layer extras apply. Callers pass the model's own `layer_types` list
# straight from config.json's text_config, so the schema cannot drift from the
# checkpoint.
# ---------------------------------------------------------------------------


def dense_dump_names_for_layer(layer_idx: int, layer_type: str) -> tuple:
    """Per-layer dump names for one dense layer, in forward order."""

    if layer_type == LAYER_TYPE_LINEAR:
        extra = DENSE_PER_LAYER_LINEAR_EXTRA
    elif layer_type == LAYER_TYPE_FULL:
        extra = DENSE_PER_LAYER_FULL_EXTRA
    else:
        raise ValueError(
            f"layer {layer_idx}: unknown layer_type {layer_type!r}; "
            f"expected {LAYER_TYPE_LINEAR!r} or {LAYER_TYPE_FULL!r}"
        )

    # Mixer internals are emitted before `mixer_out` so the ordering matches the
    # forward pass and a diff walks the layer in execution order.
    ordered = (
        DENSE_PER_LAYER_COMMON[:1]      # input_norm_out
        + extra                          # mixer internals
        + DENSE_PER_LAYER_COMMON[1:]     # mixer_out .. mlp_residual_out
    )
    return tuple(name.replace(".N.", f".{layer_idx}.") for name in ordered)


def dense_required_dump_names(layer_types: Sequence[str]) -> Iterable[str]:
    """Full dense dump-name sequence for a model with the given layer types."""

    for name in DENSE_GLOBAL_PREFIX:
        yield name
    for layer_idx, layer_type in enumerate(layer_types):
        for name in dense_dump_names_for_layer(layer_idx, layer_type):
            yield name
    for name in DENSE_GLOBAL_SUFFIX:
        yield name


def validate_dense_dump_schema(
    dumps: Mapping[str, torch.Tensor], *, layer_types: Sequence[str]
) -> None:
    """Raise if any dense required dump name is absent."""

    missing = [name for name in dense_required_dump_names(layer_types) if name not in dumps]
    if missing:
        raise ValueError("missing reference dumps: " + ", ".join(missing))


# ---------------------------------------------------------------------------
# S0.4 — tolerances.
#
# Two numbers, not one. A per-tensor tolerance alone lets a 64-layer model pass
# every local gate and still produce garbage logits, because per-layer error
# compounds. `cumulative` is checked against dumps that sit downstream of many
# layers (final_norm_out, head_logits) and is deliberately looser.
#
# These defaults are STARTING POINTS measured against nothing yet. Whoever runs
# the first golden capture must replace them with values derived from an
# fp32-vs-bf16 reference-against-reference run, and record that run's metadata.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToleranceSpec:
    """Absolute/relative tolerance pair for one comparison class."""

    atol: float
    rtol: float

    def describe(self) -> str:
        return f"atol={self.atol:g} rtol={self.rtol:g}"


@dataclass(frozen=True)
class TolerancePolicy:
    per_layer: ToleranceSpec
    cumulative: ToleranceSpec
    # Logits get their own budget: a 248,320-wide argmax is far more forgiving
    # of small absolute error than a hidden-state diff, but rank flips near the
    # top-1/top-2 boundary are what actually break generation. Compare BOTH the
    # tensor and the argmax; the argmax check is not a tolerance, it is exact.
    logits: ToleranceSpec
    require_exact_argmax: bool = True


# TAPID runs fp32 kernels in the bring-up slice while the reference keeps fp32
# accumulation, so per-layer error should be near machine epsilon. Loosen only
# with evidence.
DEFAULT_DENSE_TOLERANCES = TolerancePolicy(
    per_layer=ToleranceSpec(atol=1e-4, rtol=1e-4),
    cumulative=ToleranceSpec(atol=2e-3, rtol=2e-3),
    logits=ToleranceSpec(atol=5e-3, rtol=5e-3),
)


@dataclass(frozen=True)
class DumpComparison:
    name: str
    passed: bool
    max_abs_diff: float
    max_rel_diff: float
    tolerance: str
    detail: str = ""

    def describe(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        base = (
            f"[{status}] {self.name}: max_abs={self.max_abs_diff:.3e} "
            f"max_rel={self.max_rel_diff:.3e} ({self.tolerance})"
        )
        return f"{base} {self.detail}".rstrip()


def compare_dump(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    tol: ToleranceSpec,
) -> DumpComparison:
    """Compare one dump against its golden tensor. Shape mismatch is a failure,
    not an exception: the caller wants the full report, not the first error."""

    if actual.shape != expected.shape:
        return DumpComparison(
            name=name,
            passed=False,
            max_abs_diff=float("inf"),
            max_rel_diff=float("inf"),
            tolerance=tol.describe(),
            detail=f"shape mismatch: got {tuple(actual.shape)}, want {tuple(expected.shape)}",
        )

    a = actual.detach().to(torch.float64).cpu()
    e = expected.detach().to(torch.float64).cpu()
    diff = (a - e).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    denom = e.abs().clamp_min(1e-12)
    max_rel = float((diff / denom).max()) if diff.numel() else 0.0
    passed = bool(torch.allclose(a, e, atol=tol.atol, rtol=tol.rtol))

    return DumpComparison(
        name=name,
        passed=passed,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        tolerance=tol.describe(),
    )


def compare_logits(
    actual: torch.Tensor,
    expected: torch.Tensor,
    policy: TolerancePolicy = DEFAULT_DENSE_TOLERANCES,
) -> DumpComparison:
    """Logits comparison: tolerance on values PLUS an exact argmax check."""

    result = compare_dump("head_logits", actual, expected, policy.logits)
    if not policy.require_exact_argmax or not result.passed:
        return result

    got = actual.detach().cpu().argmax(dim=-1)
    want = expected.detach().cpu().argmax(dim=-1)
    if torch.equal(got, want):
        return result

    n_bad = int((got != want).sum())
    return DumpComparison(
        name=result.name,
        passed=False,
        max_abs_diff=result.max_abs_diff,
        max_rel_diff=result.max_rel_diff,
        tolerance=result.tolerance,
        detail=f"argmax differs on {n_bad}/{got.numel()} positions",
    )


# ---------------------------------------------------------------------------
# S0.3 — artifact persistence.
#
# A golden bundle is worthless without the metadata that makes it reproducible.
# `transformers_version` in particular: OVERVIEW §10 warns that the checkpoint's
# own recorded version does NOT freeze implementation behavior, so we record the
# version actually installed at capture time.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceMetadata:
    model_id: str
    model_revision: str
    transformers_version: str
    torch_version: str
    dtype_policy: str            # e.g. "weights=bf16, accumulate=fp32"
    input_ids: Sequence[int]
    layer_types: Sequence[str]
    n_layers: int
    notes: str = ""


def save_reference_bundle(
    directory: str,
    dumps: Mapping[str, torch.Tensor],
    metadata: ReferenceMetadata,
    tolerances: TolerancePolicy = DEFAULT_DENSE_TOLERANCES,
) -> None:
    """Persist dumps + metadata + tolerances as a self-describing bundle."""

    os.makedirs(directory, exist_ok=True)
    torch.save({name: t for name, t in dumps.items()}, os.path.join(directory, "dumps.pt"))
    with open(os.path.join(directory, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {**asdict(metadata),
                             "input_ids": list(metadata.input_ids),
                             "layer_types": list(metadata.layer_types)},
                "tolerances": {
                    "per_layer": asdict(tolerances.per_layer),
                    "cumulative": asdict(tolerances.cumulative),
                    "logits": asdict(tolerances.logits),
                    "require_exact_argmax": tolerances.require_exact_argmax,
                },
                "dump_names": list(dumps.keys()),
            },
            fh,
            indent=2,
        )


def load_reference_bundle(directory: str):
    """Return (dumps, metadata_dict, tolerances_dict) for a saved bundle."""

    dumps = torch.load(os.path.join(directory, "dumps.pt"), map_location="cpu")
    with open(os.path.join(directory, "metadata.json"), encoding="utf-8") as fh:
        sidecar = json.load(fh)
    return dumps, sidecar["metadata"], sidecar["tolerances"]
