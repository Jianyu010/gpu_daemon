"""Drop-in golden cases — the Python half of the kernel-developer surface.

The C++ side of this scaffold is drop-in: put a `.cu` in `models/workerop/qwen3_6_27b_dense/`
and the Makefile globs it up, no shared file edited. This package is the same
deal for goldens. Put a `.py` here and `gen_golden.py` finds it.

You do NOT edit `golden_cases.py` to add a kernel. That file holds the cases the
model port itself needs; it is not a registry everyone has to touch. Nothing in
this package is imported by the core cases, so a broken module here cannot break
the shipped goldens — it fails loudly, by name, at discovery time.

WRITE ONE LIKE THIS
-------------------

    # python/tapid/phase5b/cases_dev/my_kernel.py
    import torch
    from ..golden import randn

    def ref_my_kernel(x, weight):
        \"\"\"THE EXECUTABLE SPEC. If the CUDA body disagrees with this
        function, one of the two is wrong, and the argument is settled by
        reading this — not by reading the kernel.\"\"\"
        return x.float() * weight.float()

    def case_my_kernel(d):
        x = randn((d["rows"], d["hidden"]), seed=4242)
        w = randn((d["hidden"],), seed=4243)
        return {"x": x, "weight": w, "expected": ref_my_kernel(x, w)}

    CASES = {"my_kernel": case_my_kernel}

Then:

    python scripts/gen_golden.py --case my_kernel
    ./scripts/kdev.sh my_kernel        # after adding your kKernels[] row

MODULE CONTRACT
---------------
Two module-level names, both optional but `CASES` is what makes it a case module:

  CASES       dict: case name -> fn(dims) -> {tensor name: torch.Tensor}
              Must include an "expected" tensor; that is what the runner diffs
              against. Every random draw must come from `golden.randn` or a
              `golden.seeded` generator — regenerating on another machine has to
              produce identical bytes or these are not a fixed dataset.

  EXTRA_DIMS  dict: tier name ("tiny"/"real") -> extra dims merged into that
              tier's dict before your case fn is called. Use it when your kernel
              needs a dimension the shipped tiers do not carry. Redefining a key
              that already exists is an error, not an override — a case that
              silently moved `hidden` would corrupt every other case's shapes.

  HF_BACKED   set of case names in this module that cannot be produced
              analytically and must be skipped by the default sweep (they need a
              real module, a checkpoint, or a network fetch). Optional.

A case name that collides with a shipped case or with another dev module is a
hard error naming both sides. Two people cannot silently own one golden.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Dict, Mapping, Tuple


CaseFn = Callable[[Mapping], Dict[str, Any]]


def _merge(dst: Dict[str, Any], src: Mapping, origin: str, owners: Dict[str, str],
           what: str) -> None:
    for key, value in src.items():
        if key in dst:
            raise ValueError(
                f"duplicate {what} {key!r}: defined by {owners[key]} and again by "
                f"{origin}. Rename one — two modules cannot own the same {what}."
            )
        dst[key] = value
        owners[key] = origin


def discover(extra_modules: Tuple[str, ...] = ()) -> Tuple[Dict[str, CaseFn],
                                                           Dict[str, Dict[str, Any]],
                                                           frozenset]:
    """Import every module in this package (plus any `extra_modules` by dotted
    path) and merge their CASES / EXTRA_DIMS / HF_BACKED.

    Import errors are NOT swallowed: a dev case module that does not import is a
    broken case, and finding out at generation time with a traceback beats
    finding out because a golden silently never appeared.
    """
    cases: Dict[str, CaseFn] = {}
    case_owner: Dict[str, str] = {}
    extra_dims: Dict[str, Dict[str, Any]] = {}
    dim_owner: Dict[str, Dict[str, str]] = {}
    hf_backed: set = set()

    names = [m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_")]
    modules = [f"{__name__}.{n}" for n in sorted(names)] + list(extra_modules)

    for dotted in modules:
        mod = importlib.import_module(dotted)
        origin = getattr(mod, "__file__", dotted)
        _merge(cases, getattr(mod, "CASES", {}), origin, case_owner, "case")
        for tier, dims in getattr(mod, "EXTRA_DIMS", {}).items():
            _merge(extra_dims.setdefault(tier, {}), dims, origin,
                   dim_owner.setdefault(tier, {}), f"{tier} dim")
        hf_backed |= set(getattr(mod, "HF_BACKED", ()))

    return cases, extra_dims, frozenset(hf_backed)
