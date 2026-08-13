"""Individual packed-carrier goldens for the FullAttention WorkerOps.

The shipped per-op goldens (`qk_norm_rope` / `full_attn_prefill`) ship SEPARATE
q/k/v tensors, which cannot bind to the packed-carrier kernels under
`MAX_JOB_INPUTS=2`. These ship the PACKED carrier each kernel actually consumes.

The kdev runner stamps `ctx.params.gemm.split_k` with the `split_k` word in the
`kKernels[]` row; the FA kernels decode their reduced dims from it. These cases
use the tiny-tier head structure (n_q_heads=6, n_kv_heads=2, head_dim=32) so the
row's `EncodeParams(fa_e2e::kDims, false)` matches.

Weights are individual k-major tensors (not the packed e2e buffer), so the
kernels run their non-packed weight path while still decoding dims.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping

import torch

from ..golden import randn


THETA = 10_000_000.0
EPS = 1e-6


def _rope(x: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """Partial RoPE over the first `rotary_dim` dims (rotate_half form)."""
    # x: [rows, heads, hd]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    rows = x.shape[0]
    pos = torch.arange(rows, dtype=torch.float32)
    inv = 1.0 / (THETA ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
    ang = pos.unsqueeze(1) * inv.unsqueeze(0)                      # [rows, ROT/2]
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1).unsqueeze(1)   # [rows, 1, ROT]
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1).unsqueeze(1)
    out_rot = x_rot * cos + rotated * sin
    return torch.cat((out_rot, x_pass), dim=-1)


def _causal_gqa(q, k, v, nq, nkv, hd):
    """Causal GQA attention, no gate. q/k/v [rows, heads*hd] (raw, unnormalized)."""
    rows = q.shape[0]
    gqa = nq // nkv
    qh = q.float().view(rows, nq, hd).transpose(0, 1)                       # [NQ, R, HD]
    kh = k.float().view(rows, nkv, hd).transpose(0, 1).repeat_interleave(gqa, 0)
    vh = v.float().view(rows, nkv, hd).transpose(0, 1).repeat_interleave(gqa, 0)
    scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(hd)                    # [NQ, R, R]
    mask = torch.triu(torch.full((rows, rows), float("-inf")), diagonal=1)
    probs = torch.softmax(scores + mask, dim=-1)
    out = probs @ vh                                                         # [NQ, R, HD]
    return out.transpose(0, 1).reshape(rows, nq * hd)


def case_fa_qkv_proj(d: Mapping) -> Dict[str, torch.Tensor]:
    rows, hidden = d["rows"], d["hidden"]
    nq, nkv, hd = d["n_q_heads"], d["n_kv_heads"], d["head_dim"]
    q_dim, k_dim = nq * hd, nkv * hd
    x = randn((rows, hidden), seed=710001, scale=0.1)
    wq = randn((hidden, 2 * q_dim), seed=710002, scale=0.05)   # [in, out] k-major
    wk = randn((hidden, k_dim), seed=710003, scale=0.05)
    wv = randn((hidden, k_dim), seed=710004, scale=0.05)
    expected = torch.cat([x.float() @ wq.float(),
                          x.float() @ wk.float(),
                          x.float() @ wv.float()], dim=-1)
    return {
        "x": x, "wq_kmajor": wq, "wk_kmajor": wk, "wv_kmajor": wv,
        "expected": expected,
    }


def case_fa_qk_norm_rope(d: Mapping) -> Dict[str, torch.Tensor]:
    rows = d["rows"]
    nq, nkv, hd, rot = d["n_q_heads"], d["n_kv_heads"], d["head_dim"], d["rotary_dim"]
    q_dim, k_dim = nq * hd, nkv * hd
    q = randn((rows, q_dim), seed=720001, scale=0.5)
    gate = randn((rows, q_dim), seed=720002, scale=0.5)
    k = randn((rows, k_dim), seed=720003, scale=0.5)
    v = randn((rows, k_dim), seed=720004, scale=0.5)
    q_w = randn((hd,), seed=720005, scale=0.1) + 1.0   # already includes +1
    k_w = randn((hd,), seed=720006, scale=0.1) + 1.0

    qn = q.view(rows, nq, hd)
    kn = k.view(rows, nkv, hd)
    qn = qn * torch.rsqrt(qn.square().mean(-1, keepdim=True) + EPS) * q_w
    kn = kn * torch.rsqrt(kn.square().mean(-1, keepdim=True) + EPS) * k_w
    q_out = _rope(qn, rot).reshape(rows, q_dim)
    k_out = _rope(kn, rot).reshape(rows, k_dim)

    x = torch.cat([q, gate, k, v], dim=-1)                       # packed carrier
    expected = torch.cat([q_out, gate, k_out, v], dim=-1)
    return {"x": x, "q_norm": q_w, "k_norm": k_w, "expected": expected}


def case_fa_full_attn(d: Mapping) -> Dict[str, torch.Tensor]:
    rows = d["rows"]
    nq, nkv, hd = d["n_q_heads"], d["n_kv_heads"], d["head_dim"]
    q_dim, k_dim = nq * hd, nkv * hd
    q = randn((rows, q_dim), seed=730001, scale=0.3)   # already normed+roped
    gate = randn((rows, q_dim), seed=730002, scale=0.3)
    k = randn((rows, k_dim), seed=730003, scale=0.3)
    v = randn((rows, k_dim), seed=730004, scale=0.3)

    attn = _causal_gqa(q, k, v, nq, nkv, hd)
    out = attn * (gate * torch.sigmoid(gate))                    # swish gate
    x = torch.cat([q, gate, k, v], dim=-1)                       # packed carrier
    return {"x": x, "expected": out}


def case_fa_out_proj_accum(d: Mapping) -> Dict[str, torch.Tensor]:
    rows, hidden = d["rows"], d["hidden"]
    nq, hd = d["n_q_heads"], d["head_dim"]
    q_dim = nq * hd
    attn = randn((rows, q_dim), seed=740001, scale=0.1)          # gated attn out
    wo = randn((q_dim, hidden), seed=740002, scale=0.05)         # [q_dim, hidden] k-major
    residual = randn((rows, hidden), seed=740003, scale=1.0)

    # The runner stamps ctx.in_stride = in(0).cols = q_dim, so BOTH inputs are
    # read at stride q_dim. Pad residual to q_dim (q_dim >= hidden at tiny).
    k_pad = max(q_dim, hidden)
    attn_pad = attn if q_dim >= hidden else torch.cat(
        [attn, torch.zeros(rows, k_pad - q_dim)], dim=-1)
    res_pad = residual if hidden >= q_dim else torch.cat(
        [residual, torch.zeros(rows, k_pad - hidden)], dim=-1)

    expected = attn.float() @ wo.float() + residual.float()
    return {
        "x": attn_pad, "residual": res_pad, "wo_kmajor": wo,
        "expected": expected,
    }


CASES = {
    "fa_qkv_proj": case_fa_qkv_proj,
    "fa_qk_norm_rope": case_fa_qk_norm_rope,
    "fa_full_attn": case_fa_full_attn,
    "fa_out_proj_accum": case_fa_out_proj_accum,
}
