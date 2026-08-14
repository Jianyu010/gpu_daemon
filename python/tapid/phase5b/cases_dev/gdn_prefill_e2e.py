"""Independent numerical oracle for the reduced-width GDN prefill SOP.

This fixture intentionally uses deterministic synthetic FP32 values. It covers
the complete prefill data path while avoiding checkpoint/model dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Tuple

import torch
import torch.nn.functional as F


ROWS = 257
HIDDEN = 128
NK = 2
DK = 16
NV = 6
DV = 16
CONV_WIDTH = 4
QKV = 2 * NK * DK + NV * DV
VALUE = NV * DV
BA = 2 * NV
PACKED = 131072


def layout_offsets() -> Tuple[int, ...]:
    rms = 0
    qkvz = rms + HIDDEN
    ba = qkvz + HIDDEN * (QKV + VALUE)
    conv = ba + HIDDEN * BA
    a_log = conv + QKV * CONV_WIDTH
    dt_bias = a_log + NV
    gate_norm = dt_bias + NV
    out_proj = gate_norm + DV
    used = out_proj + VALUE * HIDDEN
    return rms, qkvz, ba, conv, a_log, dt_bias, gate_norm, out_proj, used


def _wave(n: int, scale: float, phase: int) -> torch.Tensor:
    index = torch.arange(n, dtype=torch.int64)
    return ((((index * 37 + phase) % 101).float() - 50.0) / 50.0) * scale


def make_fixture() -> Tuple[torch.Tensor, torch.Tensor]:
    x = _wave(ROWS * HIDDEN, 0.20, 11).reshape(ROWS, HIDDEN)
    packed = torch.zeros(PACKED, dtype=torch.float32)
    rms, qkvz, ba, conv, a_log, dt_bias, gate_norm, out_proj, _ = layout_offsets()

    packed[rms:qkvz] = 1.0 + _wave(HIDDEN, 0.08, 3)
    packed[qkvz:ba] = _wave(HIDDEN * (QKV + VALUE), 0.035, 7)
    packed[ba:conv] = _wave(HIDDEN * BA, 0.035, 13)

    conv_weights = _wave(QKV * CONV_WIDTH, 0.12, 17).reshape(QKV, CONV_WIDTH)
    conv_weights[:, -1] += 0.20
    packed[conv:a_log] = conv_weights.reshape(-1)

    packed[a_log:dt_bias] = -2.0 + _wave(NV, 0.20, 19)
    packed[dt_bias:gate_norm] = -1.0 + _wave(NV, 0.20, 23)
    packed[gate_norm:out_proj] = 1.0 + _wave(DV, 0.08, 29)
    packed[out_proj:out_proj + VALUE * HIDDEN] = _wave(
        VALUE * HIDDEN, 0.04, 31
    )
    return x, packed


def _unpack(packed: torch.Tensor):
    rms, qkvz, ba, conv, a_log, dt_bias, gate_norm, out_proj, used = layout_offsets()
    if packed.dtype != torch.float32 or packed.ndim != 1 or packed.numel() < used:
        raise ValueError(f"packed weights must be flat FP32 with at least {used} elements")
    return {
        "rms": packed[rms:qkvz],
        "qkvz": packed[qkvz:ba].reshape(HIDDEN, QKV + VALUE),
        "ba": packed[ba:conv].reshape(HIDDEN, BA),
        "conv": packed[conv:a_log].reshape(QKV, CONV_WIDTH),
        "a_log": packed[a_log:dt_bias],
        "dt_bias": packed[dt_bias:gate_norm],
        "gate_norm": packed[gate_norm:out_proj],
        "out_proj": packed[out_proj:used].reshape(VALUE, HIDDEN),
    }


def ref_gdn_prefill(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """Compute zero-state GDN prefill without calling any CUDA WorkerOP body."""

    if x.shape != (ROWS, HIDDEN) or x.dtype != torch.float32:
        raise ValueError(f"x must be FP32 with shape {(ROWS, HIDDEN)}")
    w = _unpack(packed)

    rms = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    rms = rms * w["rms"]
    qkvz = rms @ w["qkvz"]
    ba = rms @ w["ba"]

    qkv = qkvz[:, :QKV]
    z = qkvz[:, QKV:]
    padded = F.pad(qkv.T.unsqueeze(0), (CONV_WIDTH - 1, 0))
    conv = F.conv1d(
        padded, w["conv"].unsqueeze(1), groups=QKV
    ).squeeze(0).T
    conv = F.silu(conv)

    q, k, v = torch.split(conv, [NK * DK, NK * DK, NV * DV], dim=-1)
    q = q.reshape(ROWS, NK, DK)
    k = k.reshape(ROWS, NK, DK)
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    v = v.reshape(ROWS, NV, DV)

    b, a = ba.chunk(2, dim=-1)
    g = -torch.exp(w["a_log"]) * F.softplus(a + w["dt_bias"])
    beta = torch.sigmoid(b)

    q = q.repeat_interleave(NV // NK, dim=1)
    k = k.repeat_interleave(NV // NK, dim=1)
    state = torch.zeros(NV, DV, DK, dtype=torch.float32)
    scan_rows = []
    q_scale = 1.0 / math.sqrt(DK)
    for row in range(ROWS):
        state = state * torch.exp(g[row]).reshape(NV, 1, 1)
        kv_mem = torch.einsum("hdk,hk->hd", state, k[row])
        delta = (v[row] - kv_mem) * beta[row].reshape(NV, 1)
        state = state + torch.einsum("hd,hk->hdk", delta, k[row])
        scan_rows.append(torch.einsum("hdk,hk->hd", state, q[row] * q_scale))
    scan = torch.stack(scan_rows).reshape(ROWS, VALUE)

    scan = scan.reshape(ROWS, NV, DV)
    scan = scan * torch.rsqrt(scan.square().mean(dim=-1, keepdim=True) + 1e-6)
    gated = (scan * w["gate_norm"].reshape(1, 1, DV)).reshape(ROWS, VALUE)
    gated = gated * F.silu(z)
    return gated @ w["out_proj"] + x


def build_case(_dims: Mapping | None = None) -> Dict[str, torch.Tensor]:
    x, packed = make_fixture()
    return {
        "x": x,
        "packed_weights": packed,
        "dims": torch.tensor([ROWS, HIDDEN, NK, DK, NV, DV], dtype=torch.int32),
        "layout": torch.tensor(layout_offsets(), dtype=torch.int64),
        "expected": ref_gdn_prefill(x, packed),
    }


CASES = {"gdn_prefill_e2e": build_case}
EXTRA_DIMS = {"tiny": {"gdn_prefill_rows": ROWS}}
