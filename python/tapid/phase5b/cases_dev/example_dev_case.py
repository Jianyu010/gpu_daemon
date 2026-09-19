"""TEMPLATE — copy this file to add a golden for your kernel.

Nothing in the model depends on it. It exists so a developer can run the whole
loop green once, on a fresh checkout, before writing anything real:

    python scripts/gen_golden.py --case example_dev_scale
    ls tests/golden/tiny/example_dev_scale.tapidgold

It is the Python mirror of `models/workerop/qwen3_6_27b_dense/example_workerop.cu`. Dropping a
file in this directory is the only step — no shared registry to edit, no
Makefile, no import to add anywhere.
"""

from __future__ import annotations

from typing import Dict, Mapping

import torch

from ..golden import randn


# ---------------------------------------------------------------------------
# The reference. THIS IS THE EXECUTABLE SPEC of the kernel.
#
# Write it the clearest way you can, not the fastest — it is never on a hot
# path, and its whole job is to be obviously correct when someone reads it to
# settle an argument with a CUDA body. fp32 throughout.
# ---------------------------------------------------------------------------
def ref_example_dev_scale(x: torch.Tensor, weight: torch.Tensor,
                          bias: torch.Tensor) -> torch.Tensor:
    """y = x * weight + bias, weight and bias broadcast over columns."""
    return x.float() * weight.float() + bias.float()


# ---------------------------------------------------------------------------
# The case. Returns every tensor the CUDA runner needs, by name.
#
# The names here are what you write in the `kKernels[]` row in
# tests/ut/models/qwen27b_kernel_test.cu:
#
#   {"example_dev_scale", qwen27b::op::YourOp, /*n_in=*/1, /*n_wt=*/2,
#    {"x", nullptr}, {"weight", "bias", nullptr}, "expected", 1e-4f, 1e-4f},
#
#   "x"        -> ctx.in(0)
#   "weight"   -> ctx.weight(0)
#   "bias"     -> ctx.weight(1)
#   "expected" -> what you are diffed against
#
# `d` is the tier dims dict (TINY or REAL from golden_cases.py, plus any
# EXTRA_DIMS this module declares). Derive every shape from it — never hardcode
# a size, or your case only works on one tier.
#
# EVERY random draw must be seeded. `randn(shape, seed=...)` is the only source
# you should use. Regenerating on another machine must produce identical bytes,
# or these stop being a fixed dataset and a golden diff stops meaning anything.
# Pick seeds nobody else is using; collisions are harmless but confusing.
# ---------------------------------------------------------------------------
def case_example_dev_scale(d: Mapping) -> Dict[str, torch.Tensor]:
    x = randn((d["rows"], d["hidden"]), seed=770001)
    w = randn((d["hidden"],), seed=770002, scale=0.5) + 1.0
    b = randn((d["hidden"],), seed=770003, scale=0.1)
    return {
        "x": x,
        "weight": w,
        "bias": b,
        "expected": ref_example_dev_scale(x, w, b),
    }


# ---------------------------------------------------------------------------
# The registry. This is what discovery reads.
# ---------------------------------------------------------------------------
CASES = {
    "example_dev_scale": case_example_dev_scale,
}

# Uncomment if your kernel needs a dimension the shipped tiers do not carry.
# Adding a key that already exists is an error, not an override.
#
# EXTRA_DIMS = {
#     "tiny": {"my_window": 8},
#     "real": {"my_window": 64},
# }

# Uncomment for a case that cannot be produced analytically (needs a real
# module, a checkpoint, or a network fetch). Listed names are skipped by the
# default sweep and must be asked for by name with --case.
#
# HF_BACKED = {"my_module_backed_case"}
