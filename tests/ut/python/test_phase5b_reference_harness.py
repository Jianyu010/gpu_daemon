"""Phase 5b Step 0 reference-harness tests."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"))

from tapid.phase5b.reference_harness import (  # noqa: E402
    REQUIRED_DUMP_NAMES,
    HookSpec,
    collect_reference_dumps,
    validate_dump_schema,
)


class AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1.0


class Router(torch.nn.Module):
    def forward(self, x):
        logits = x + 10.0
        ids = torch.ones(x.shape[:-1] + (2,), dtype=torch.int64)
        weights = torch.full(x.shape[:-1] + (2,), 0.5, dtype=torch.float32)
        return logits, ids, weights


class TinyPrefill(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = AddOne()
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "pre_norm": AddOne(),
                        "mixer": AddOne(),
                        "router": Router(),
                        "expert": AddOne(),
                        "recombine": AddOne(),
                        "residual": AddOne(),
                    }
                )
            ]
        )
        self.final_norm = AddOne()
        self.head = AddOne()

    def forward(self, x):
        x = self.embed(x)
        layer = self.layers[0]
        x = layer["pre_norm"](x)
        x = layer["mixer"](x)
        router_logits, router_ids, router_weights = layer["router"](x)
        x = layer["expert"](x + router_logits * 0.0 + router_weights.sum(-1, keepdim=True) * 0.0)
        x = layer["recombine"](x + router_ids.to(x.dtype).sum(-1, keepdim=True) * 0.0)
        x = layer["residual"](x)
        x = self.final_norm(x)
        return self.head(x)


def test_required_dump_names_match_phase5b_overview():
    assert REQUIRED_DUMP_NAMES == (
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


def test_collect_reference_dumps_from_forward_hooks():
    model = TinyPrefill()
    hook_points = {
        "embed_out": HookSpec("embed"),
        "layer.0.pre_norm_out": HookSpec("layers.0.pre_norm"),
        "layer.0.mixer_out": HookSpec("layers.0.mixer"),
        "layer.0.router_logits": HookSpec("layers.0.router", output_index=0),
        "layer.0.router_topk_ids": HookSpec("layers.0.router", output_index=1),
        "layer.0.router_topk_weights": HookSpec("layers.0.router", output_index=2),
        "layer.0.expert_out": HookSpec("layers.0.expert"),
        "layer.0.recombine_out": HookSpec("layers.0.recombine"),
        "layer.0.residual_out": HookSpec("layers.0.residual"),
        "final_norm_out": HookSpec("final_norm"),
        "head_logits": HookSpec("head"),
    }

    dumps = collect_reference_dumps(
        model,
        forward_args=(torch.zeros(2, 3, dtype=torch.float32),),
        hook_points=hook_points,
    )

    assert tuple(dumps) == tuple(hook_points)
    assert dumps["embed_out"].device.type == "cpu"
    assert dumps["layer.0.router_topk_ids"].dtype == torch.int64
    assert torch.equal(dumps["head_logits"], torch.full((2, 3), 8.0))


def test_validate_dump_schema_requires_every_overview_name_for_each_layer():
    dumps = {"embed_out": torch.zeros(1), "final_norm_out": torch.zeros(1), "head_logits": torch.zeros(1)}

    with pytest.raises(ValueError, match="layer.0.pre_norm_out"):
        validate_dump_schema(dumps, n_layers=1)
