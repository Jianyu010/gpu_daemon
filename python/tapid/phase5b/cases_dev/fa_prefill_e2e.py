"""Independent numerical oracle for the reduced-width FullAttention prefill SOP.

Mirrors the GDN e2e fixture: deterministic synthetic FP32 values, complete
prefill data path, no checkpoint/model dependency. Covers the FA layer:
  qkv projection -> QK RMSNorm + partial RoPE -> causal GQA attention
  -> sigmoid output gate -> o_proj + residual.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Tuple

import torch


ROWS = 257
HIDDEN = 128
NQ = 6
NKV = 2
HD = 32
ROT = HD // 4  # 8, partial_rotary_factor 0.25
Q_DIM = NQ * HD
GATE_DIM = Q_DIM
K_DIM = NKV * HD
V_DIM = K_DIM
PACKED_QKV = Q_DIM + GATE_DIM + K_DIM + V_DIM
GQA = NQ // NKV
THETA = 10_000_000.0
EPS = 1e-6
PACKED = 131072


def layout_offsets() -> Tuple[int, ...]:
    rms = 0
    wq = rms + HIDDEN
    wk = wq + HIDDEN * (Q_DIM + GATE_DIM)
    wv = wk + HIDDEN * K_DIM
    q_norm = wv + HIDDEN * V_DIM
    k_norm = q_norm + HD
    wo = k_norm + HD
    used = wo + Q_DIM * HIDDEN
    return rms, wq, wk, wv, q_norm, k_norm, wo, used


def _wave(n: int, scale: float, phase: int) -> torch.Tensor:
    index = torch.arange(n, dtype=torch.int64)
    return ((((index * 37 + phase) % 101).float() - 50.0) / 50.0) * scale


def make_fixture() -> Tuple[torch.Tensor, torch.Tensor]:
    x = _wave(ROWS * HIDDEN, 0.20, 11).reshape(ROWS, HIDDEN)
    packed = torch.zeros(PACKED, dtype=torch.float32)
    rms, wq, wk, wv, q_norm, k_norm, wo, used = layout_offsets()

    packed[rms:wq] = 1.0 + _wave(HIDDEN, 0.08, 3)
    packed[wq:wk] = _wave(HIDDEN * (Q_DIM + GATE_DIM), 0.05, 7)
    packed[wk:wv] = _wave(HIDDEN * K_DIM, 0.05, 13)
    packed[wv:q_norm] = _wave(HIDDEN * V_DIM, 0.05, 17)
    packed[q_norm:k_norm] = 1.0 + _wave(HD, 0.08, 19)
    packed[k_norm:wo] = 1.0 + _wave(HD, 0.08, 23)
    packed[wo:used] = _wave(Q_DIM * HIDDEN, 0.04, 29)
    return x, packed


def _unpack(packed: torch.Tensor):
    rms, wq, wk, wv, q_norm, k_norm, wo, used = layout_offsets()
    if packed.dtype != torch.float32 or packed.ndim != 1 or packed.numel() < used:
        raise ValueError(f"packed weights must be flat FP32 with at least {used} elements")
    return {
        "rms": packed[rms:wq],
        "wq": packed[wq:wk].reshape(HIDDEN, Q_DIM + GATE_DIM),
        "wk": packed[wk:wv].reshape(HIDDEN, K_DIM),
        "wv": packed[wv:q_norm].reshape(HIDDEN, V_DIM),
        "q_norm": packed[q_norm:k_norm],
        "k_norm": packed[k_norm:wo],
        "wo": packed[wo:used].reshape(Q_DIM, HIDDEN),
    }


def _rope(x: torch.Tensor) -> torch.Tensor:
    """Partial RoPE over the first ROT dims of each head. Matches ref_partial_rope."""
    # x: [rows, heads, HD]
    x_rot, x_pass = x[..., :ROT], x[..., ROT:]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    pos = torch.arange(ROWS, dtype=torch.float32)
    inv = 1.0 / (THETA ** (torch.arange(0, ROT, 2).float() / ROT))
    ang = pos.unsqueeze(1) * inv.unsqueeze(0)  # [rows, ROT/2]
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1).unsqueeze(1)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1).unsqueeze(1)
    out_rot = x_rot * cos + rotated * sin
    return torch.cat((out_rot, x_pass), dim=-1)


def ref_fa_prefill(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    if x.shape != (ROWS, HIDDEN) or x.dtype != torch.float32:
        raise ValueError(f"x must be FP32 with shape {(ROWS, HIDDEN)}")
    w = _unpack(packed)
    x_orig = x  # residual is the raw input, added back after o_proj

    # input RMSNorm
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS) * w["rms"]

    # projections (packed layout: [q | gate | k | v])
    q_gate = x @ w["wq"]                     # [rows, Q_DIM + GATE_DIM]
    q = q_gate[:, :Q_DIM]
    gate = q_gate[:, Q_DIM:]
    k = x @ w["wk"]
    v = x @ w["wv"]

    # per-head QK RMSNorm (weights already include the +1 offset)
    q = q.reshape(ROWS, NQ, HD)
    k = k.reshape(ROWS, NKV, HD)
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + EPS) * w["q_norm"]
    k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + EPS) * w["k_norm"]

    # partial RoPE
    q = _rope(q)
    k = _rope(k)

    # causal GQA attention
    q = q.reshape(ROWS, NQ, HD)
    k = k.reshape(ROWS, NKV, HD).repeat_interleave(GQA, dim=1)   # [rows, NQ, HD]
    v = v.reshape(ROWS, NKV, HD).repeat_interleave(GQA, dim=1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(HD)           # [rows, NQ, ROWS, ROWS]? no
    # q: [rows, NQ, HD], k: [rows, NQ, HD] -> per-head matmul
    qh = q.transpose(0, 1)      # [NQ, rows, HD]
    kh = k.transpose(0, 1)      # [NQ, rows, HD]
    vh = v.transpose(0, 1)
    scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(HD)         # [NQ, rows, rows]
    mask = torch.triu(torch.full((ROWS, ROWS), float("-inf")), diagonal=1)
    probs = torch.softmax(scores + mask, dim=-1)
    attn = (probs @ vh).transpose(0, 1).reshape(ROWS, Q_DIM)     # [rows, Q_DIM]

    # Transformers Qwen3.6 output gate
    out = attn * torch.sigmoid(gate)

    # o_proj + residual
    return out @ w["wo"] + x_orig


def build_case(_dims: Mapping | None = None) -> Dict[str, torch.Tensor]:
    x, packed = make_fixture()
    return {
        "x": x,
        "packed_weights": packed,
        "dims": torch.tensor([ROWS, HIDDEN, NQ, NKV, HD], dtype=torch.int32),
        "layout": torch.tensor(layout_offsets(), dtype=torch.int64),
        "expected": ref_fa_prefill(x, packed),
    }


CASES = {"fa_prefill_e2e": build_case}
EXTRA_DIMS = {"tiny": {"fa_prefill_rows": ROWS}}
