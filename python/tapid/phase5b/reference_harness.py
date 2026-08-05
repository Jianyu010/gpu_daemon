"""Reference dump harness for Phase 5b text-prefill checks.

The harness is intentionally small: callers supply model-specific hook points,
and this module owns stable dump names plus capture/validation mechanics.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, Mapping, MutableMapping, Optional, Sequence

import torch


REQUIRED_DUMP_NAMES = (
    "embed_out",
    "layer.N.pre_norm_out",
    "layer.N.mixer_out",
    "layer.N.router_logits",
    "layer.N.router_topk_ids",
    "layer.N.router_topk_weights",
    "layer.N.expert_out",
    "layer.N.recombine_out",
    "layer.N.residual_out",
    "final_norm_out",
    "head_logits",
)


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
