"""Phase 5b Python tooling.

Keep package import light: golden readers are used by the standalone pipeline
without torch, while the reference harness is explicitly torch-dependent.
"""

__all__ = ["REQUIRED_DUMP_NAMES", "HookSpec", "collect_reference_dumps",
           "validate_dump_schema"]


def __getattr__(name):
    if name in __all__:
        from . import reference_harness
        return getattr(reference_harness, name)
    raise AttributeError(name)
