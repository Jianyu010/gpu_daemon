"""Gated DeltaNet scan golden — CAPTURED from the pinned Transformers module.

Every other case in `golden_cases.py` is an analytic reference stated in a dozen
readable lines. The GDN recurrence is not: its decay parameterization, the
beta/delta-rule form, the chunking boundaries and where fp32 is mandatory are
specific to this Qwen release. A plausible-looking reimplementation that is
subtly wrong is WORSE than no golden — it certifies a wrong kernel.

So this module does not implement the scan. It constructs the real
`Qwen3_5GatedDeltaNet` at fixture widths, drives it with a seeded input, and
records what the module's own scan function was handed and what it returned. The
reference is Transformers', not ours; we only hold the tape.

The captured function is `Qwen3_5GatedDeltaNet.chunk_gated_delta_rule`, which is
`fla`'s fused kernel when flash-linear-attention is installed and the pure-torch
`torch_chunk_gated_delta_rule` otherwise. We force the torch path (see
`_require_torch_reference`): a golden must be reproducible on any machine, and
the fused kernel is GPU-only and version-skewed.

    python scripts/gen_golden.py --tier tiny --gdn-from-transformers

WHAT COMES OUT
--------------
The scan consumes five operands (q, k, v, g, beta) but `MAX_JOB_INPUTS` is 2, so
the case ships them BOTH ways and the kernel author picks:

  raw, for reading and debugging
    q, k, v          [rows, v_heads * head_dim]   (q/k already head-repeated)
    g, beta          [rows, v_heads]

  packed, for binding to ctx.in(0..1) as the ABI stands today
    qkv_packed       [rows, 3 * v_heads * head_dim] = concat(q, k, v)
    g_beta           [rows, 2*v_heads]              = concat(g, beta)

NOTE on widths: q and k are captured AFTER the module's
`repeat_interleave(num_v_heads // num_k_heads)`, so all three of q/k/v are
v_heads wide here. That is what the scan actually consumes. It is NOT the conv
stage's `mixed_qkv`, which is narrower (2*key_dim + value_dim, i.e. k/v heads
un-repeated) and is `gdn_conv_silu`'s output. A kernel that fuses the repeat into
the scan wants the narrow form and must derive it from `key_dim`/`k_heads`.

  expected           [rows, v_heads * v_head_dim]   the scan output, PRE-norm
                     (the gate/norm that follows is `gdn_gate_norm`'s golden)

  shape sidecars (int32 scalars, like gdn_conv_silu's `width`)
    v_heads, k_heads, k_head_dim, v_head_dim, key_dim, value_dim
  provenance
    transformers_version  int32[3] = (major, minor, patch)

`expected` is the scan output BEFORE `self.norm(core_attn_out, z)`. That split is
deliberate: it matches the TAPID decomposition where the scan is its own
WorkerOP and the gated norm is `GdnGateNorm`. Capturing post-norm would make the
scan golden untestable in isolation.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Mapping

import torch


MODULE_PATH = "transformers.models.qwen3_5.modeling_qwen3_5"
CLASS_NAME = "Qwen3_5GatedDeltaNet"
CONFIG_NAME = "Qwen3_5TextConfig"
SCAN_ATTR = "chunk_gated_delta_rule"

# Seeds. Distinct from every analytic case's range so a collision is obvious.
SEED_WEIGHTS = 20250805
SEED_INPUT = 20250806


class GdnCaptureError(RuntimeError):
    """Raised with what WAS found, never a silent fallback.

    The exact attribute names in a given Transformers release are not treated as
    known. If the module moved, this must stop — quietly capturing the wrong
    tensor would produce a passing gate against the wrong reference, which is
    worse than having no gate.
    """


def _import_module():
    try:
        return importlib.import_module(MODULE_PATH)
    except ImportError as exc:
        raise GdnCaptureError(
            f"cannot import {MODULE_PATH}: {exc}\n"
            "The GDN scan golden is captured from the real module; there is no\n"
            "analytic fallback by design. Install a Transformers release that\n"
            "ships the qwen3_5 architecture, then re-run."
        ) from exc


def _getattr_loud(obj, name: str, what: str):
    if not hasattr(obj, name):
        present = sorted(n for n in dir(obj) if not n.startswith("_"))
        raise GdnCaptureError(
            f"{what}: no attribute {name!r} on {obj}. Present: {present}\n"
            "The pinned module's shape changed. Update this file deliberately —\n"
            "do not guess a replacement."
        )
    return getattr(obj, name)


def transformers_version_triple() -> "tuple[int, int, int]":
    import transformers

    parts = transformers.__version__.split(".")[:3]
    out = []
    for p in parts:
        digits = "".join(c for c in p if c.isdigit())
        out.append(int(digits) if digits else 0)
    while len(out) < 3:
        out.append(0)
    return tuple(out)  # type: ignore[return-value]


def _require_torch_reference(mod) -> None:
    """Refuse to capture through the fused GPU kernel.

    `fla`'s kernel and the torch reference agree to kernel tolerance, not bit
    exactly, and the fused path needs a GPU. A golden captured through it would
    not regenerate identically on another machine, which is the one property the
    whole `.tapidgold` scheme depends on.
    """
    if getattr(mod, SCAN_ATTR, None) is not None:
        raise GdnCaptureError(
            f"{MODULE_PATH}.{SCAN_ATTR} is the fused flash-linear-attention kernel.\n"
            "Goldens must regenerate byte-identically on any machine, so this case\n"
            "captures the pure-torch reference only. Re-run in an environment\n"
            "without flash-linear-attention installed (the module falls back to\n"
            "torch_chunk_gated_delta_rule automatically)."
        )


def _fixture_config(mod, d: Mapping):
    cfg_cls = _getattr_loud(mod, CONFIG_NAME, "config class")
    return cfg_cls(
        hidden_size=d["hidden"],
        intermediate_size=d["intermediate"],
        num_hidden_layers=4,
        num_attention_heads=d["n_q_heads"],
        num_key_value_heads=d["n_kv_heads"],
        head_dim=d["head_dim"],
        vocab_size=d["vocab"],
        linear_num_key_heads=d["lin_k_heads"],
        linear_num_value_heads=d["lin_v_heads"],
        linear_key_head_dim=d["lin_k_head_dim"],
        linear_value_head_dim=d["lin_v_head_dim"],
        linear_conv_kernel_dim=d["conv_width"],
        rms_norm_eps=d["eps"],
    )


def build_gdn_scan_case(d: Mapping) -> Dict[str, torch.Tensor]:
    """Construct the real GDN module, drive it once, return the scan tape."""

    mod = _import_module()
    _require_torch_reference(mod)
    gdn_cls = _getattr_loud(mod, CLASS_NAME, "GDN class")

    torch.manual_seed(SEED_WEIGHTS)           # module __init__ draws A_log/dt_bias/weights
    gdn = gdn_cls(_fixture_config(mod, d), layer_idx=0).float().eval()

    scan = _getattr_loud(gdn, SCAN_ATTR, "scan function")
    tape: Dict[str, Any] = {}

    def capturing_scan(query, key, value, **kwargs):
        result = scan(query, key, value, **kwargs)
        tape["q"], tape["k"], tape["v"] = query, key, value
        tape["g"], tape["beta"] = kwargs.get("g"), kwargs.get("beta")
        tape["core_attn_out"] = result[0] if isinstance(result, tuple) else result
        return result

    gdn.chunk_gated_delta_rule = capturing_scan

    gen = torch.Generator(device="cpu").manual_seed(SEED_INPUT)
    hidden = torch.randn(1, int(d["rows"]), int(d["hidden"]), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        gdn(hidden)

    missing = [k for k in ("q", "k", "v", "g", "beta", "core_attn_out") if tape.get(k) is None]
    if missing:
        raise GdnCaptureError(
            f"scan captured nothing for {missing}. The forward path no longer routes "
            f"through {SCAN_ATTR} with the expected keyword arguments; re-read "
            f"{MODULE_PATH}.{CLASS_NAME}.forward before changing this file."
        )

    rows = int(d["rows"])

    def flat(t: torch.Tensor) -> torch.Tensor:
        """[1, rows, ...] -> [rows, prod(rest)], contiguous fp32."""
        return t.detach().float().reshape(rows, -1).contiguous()

    q, k, v = flat(tape["q"]), flat(tape["k"]), flat(tape["v"])
    g, beta = flat(tape["g"]), flat(tape["beta"])
    expected = flat(tape["core_attn_out"])

    def i32(x: int) -> torch.Tensor:
        return torch.tensor(int(x), dtype=torch.int32)

    nk = int(gdn.num_k_heads)
    nv = int(gdn.num_v_heads)
    dk = int(gdn.head_k_dim)
    dv = int(gdn.head_v_dim)
    dim_tail = torch.tensor([float(nk), float(dk), float(nv), float(dv)],
                            dtype=torch.float32).unsqueeze(0).expand(rows, 4)

    return {
        # raw operands, as the module's own scan received them
        "q": q, "k": k, "v": v, "g": g, "beta": beta,
        # Packed form for the GdnScan pipeline body:
        #   in(0) = [q | k | v | g | beta | NK | DK | NV | DV]
        # The tail carries all dimensions so the kernel works with any tier.
        "qkv_packed": torch.cat([q, k, v, g, beta, dim_tail], dim=-1).contiguous(),
        # g_beta kept as separate raw operands for debugging
        "g_beta": torch.cat([g, beta], dim=-1).contiguous(),
        # the scan output, pre-norm
        "expected": expected,
        # shape sidecars
        "v_heads": i32(gdn.num_v_heads),
        "k_heads": i32(gdn.num_k_heads),
        "k_head_dim": i32(gdn.head_k_dim),
        "v_head_dim": i32(gdn.head_v_dim),
        "key_dim": i32(gdn.key_dim),
        "value_dim": i32(gdn.value_dim),
        # provenance — the release this tape came from
        "transformers_version": torch.tensor(transformers_version_triple(), dtype=torch.int32),
    }

# NOT exported as a dev-module CASES dict: `golden_cases.case_gdn_scan` already
# owns the "gdn_scan" name and delegates here. Two owners for one case name is
# exactly what the discovery collision check exists to prevent.
