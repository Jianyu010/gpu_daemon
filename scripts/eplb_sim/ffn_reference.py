"""
ffn_reference.py — numpy golden reference for the TAPID MoE layer (F32).

This is the correctness oracle the CUDA kernels and the end-to-end layer are checked against
(see doc/phase5_engine/DESIGN_moe_layer.md). It is pure numpy so it runs anywhere — no GPU —
and it encodes the *exact* math the device must reproduce, decomposed the same way the kernels
will be (so we can check the staged decomposition equals the fused result).

Decomposition mirrored by the kernels:
  Stage 0  GateUpSwiGLU:  H = SiLU(X @ Wg) * (X @ Wu)          [T, d_ffn]
  Stage 1  Down:          Y = H @ Wd                            [T, d_model]
Layer:
  x   = RMSNorm(h1) * gamma
  Yr  = combine over top_k experts of expert_ffn(x_token) weighted by gate weight
  Ys  = sum over shared experts of expert_ffn(x)               (no routing; all tokens)
  out = h1 + Yr + Ys                                            -> next layer's attention

DeepSeek-V2-Lite default dims: d_model=2048, d_ffn=1408, n_routed=64, top_k=6, n_shared=2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Elementwise / norm primitives
# ---------------------------------------------------------------------------

def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def rmsnorm(h: np.ndarray, gamma: Optional[np.ndarray] = None, eps: float = 1e-6) -> np.ndarray:
    """h: [T, d_model]. RMSNorm over the last axis, optional gamma scale."""
    ms = np.mean(h.astype(np.float64) ** 2, axis=-1, keepdims=True)
    out = (h / np.sqrt(ms + eps)).astype(np.float32)
    if gamma is not None:
        out = out * gamma.astype(np.float32)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Expert FFN (the two kernel stages)
# ---------------------------------------------------------------------------

def gate_up_swiglu(x: np.ndarray, wg: np.ndarray, wu: np.ndarray) -> np.ndarray:
    """Stage 0. x:[T,d_model] wg,wu:[d_model,d_ffn] -> H:[T,d_ffn]."""
    g = x.astype(np.float32) @ wg.astype(np.float32)
    u = x.astype(np.float32) @ wu.astype(np.float32)
    return (silu(g) * u).astype(np.float32)


def down_proj(h: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """Stage 1. h:[T,d_ffn] wd:[d_ffn,d_model] -> Y:[T,d_model]."""
    return (h.astype(np.float32) @ wd.astype(np.float32)).astype(np.float32)


def expert_ffn(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """Full expert FFN = down_proj(gate_up_swiglu(x))."""
    return down_proj(gate_up_swiglu(x, wg, wu), wd)


# ---------------------------------------------------------------------------
# Weights container
# ---------------------------------------------------------------------------

@dataclass
class ExpertWeights:
    wg: np.ndarray  # [d_model, d_ffn]
    wu: np.ndarray  # [d_model, d_ffn]
    wd: np.ndarray  # [d_ffn, d_model]


@dataclass
class MoELayerWeights:
    routed: List[ExpertWeights]          # len == n_routed
    shared: List[ExpertWeights]          # len == n_shared
    gamma: Optional[np.ndarray] = None   # [d_model] pre-MoE RMSNorm scale
    w_router: Optional[np.ndarray] = None  # [d_model, n_routed] gate (optional; routings can be given)


# ---------------------------------------------------------------------------
# Router (optional on-device later; here for completeness)
# ---------------------------------------------------------------------------

def route_topk(x: np.ndarray, w_router: np.ndarray, top_k: int,
               norm_topk_prob: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Simple softmax top-k router (DeepSeek's group-limited/bias variant added later on-device).

    Returns (expert_ids[T,top_k], gate_weights[T,top_k]).
    """
    logits = x.astype(np.float32) @ w_router.astype(np.float32)        # [T, n_routed]
    probs = _softmax(logits, axis=-1)
    ids = np.argsort(-probs, axis=-1)[:, :top_k]                       # [T, top_k]
    w = np.take_along_axis(probs, ids, axis=-1)
    if norm_topk_prob:
        w = w / np.clip(w.sum(axis=-1, keepdims=True), 1e-20, None)
    return ids.astype(np.int64), w.astype(np.float32)


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------------------
# Full MoE layer
# ---------------------------------------------------------------------------

def moe_layer(
    h1: np.ndarray,                       # [T, d_model] post-attention residual stream (input)
    weights: MoELayerWeights,
    expert_ids: Optional[np.ndarray] = None,   # [T, top_k]; if None and w_router set, computed
    gate_weights: Optional[np.ndarray] = None, # [T, top_k]
    top_k: int = 6,
    eps: float = 1e-6,
) -> np.ndarray:
    """out = h1 + combine(routed top_k) + shared, with x = RMSNorm(h1)*gamma."""
    h1 = h1.astype(np.float32)
    x = rmsnorm(h1, weights.gamma, eps)

    if expert_ids is None:
        assert weights.w_router is not None, "need expert_ids or w_router"
        expert_ids, gate_weights = route_topk(x, weights.w_router, top_k)
    assert gate_weights is not None

    T, d_model = h1.shape
    yr = np.zeros((T, d_model), dtype=np.float32)
    # Routed experts: weighted sum over each token's top_k experts.
    for t in range(T):
        for k in range(expert_ids.shape[1]):
            e = int(expert_ids[t, k])
            ew = weights.routed[e]
            yr[t] += gate_weights[t, k] * expert_ffn(x[t : t + 1], ew.wg, ew.wu, ew.wd)[0]

    # Shared experts: applied to all tokens, no routing.
    ys = np.zeros((T, d_model), dtype=np.float32)
    for sw in weights.shared:
        ys += expert_ffn(x, sw.wg, sw.wu, sw.wd)

    return (h1 + yr + ys).astype(np.float32)


def moe_layer_grouped(
    h1: np.ndarray,
    weights: MoELayerWeights,
    expert_ids: np.ndarray,
    gate_weights: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Same result as moe_layer but computed the way the daemon will: gather tokens per expert
    (Dispatch), run each expert FFN over its dense group once, scatter-add weighted (Combine).
    Used to validate the dispatch/combine path equals the per-token reference."""
    h1 = h1.astype(np.float32)
    x = rmsnorm(h1, weights.gamma, eps)
    T, d_model = h1.shape
    n_routed = len(weights.routed)

    # Dispatch: per-expert token-row lists.
    groups: List[List[tuple[int, float]]] = [[] for _ in range(n_routed)]
    for t in range(T):
        for k in range(expert_ids.shape[1]):
            groups[int(expert_ids[t, k])].append((t, float(gate_weights[t, k])))

    out = h1.copy()
    for e, members in enumerate(groups):
        if not members:
            continue
        rows = np.array([t for t, _ in members], dtype=np.int64)
        gws = np.array([w for _, w in members], dtype=np.float32)[:, None]
        ew = weights.routed[e]
        ye = expert_ffn(x[rows], ew.wg, ew.wu, ew.wd)  # dense group FFN once
        np.add.at(out, rows, gws * ye)                 # weighted scatter-add (Combine)

    for sw in weights.shared:
        out += expert_ffn(x, sw.wg, sw.wu, sw.wd)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Self-test: internal consistency (runnable anywhere, no GPU)
# ---------------------------------------------------------------------------

def _rand_expert(rng, d_model, d_ffn, scale=0.02):
    return ExpertWeights(
        wg=(rng.standard_normal((d_model, d_ffn)) * scale).astype(np.float32),
        wu=(rng.standard_normal((d_model, d_ffn)) * scale).astype(np.float32),
        wd=(rng.standard_normal((d_ffn, d_model)) * scale).astype(np.float32),
    )


def _self_test() -> None:
    rng = np.random.default_rng(0)
    T, d_model, d_ffn, n_routed, top_k, n_shared = 12, 64, 48, 8, 3, 2

    weights = MoELayerWeights(
        routed=[_rand_expert(rng, d_model, d_ffn) for _ in range(n_routed)],
        shared=[_rand_expert(rng, d_model, d_ffn) for _ in range(n_shared)],
        gamma=(rng.standard_normal(d_model) * 0.1 + 1.0).astype(np.float32),
        w_router=(rng.standard_normal((d_model, n_routed)) * 0.05).astype(np.float32),
    )
    h1 = (rng.standard_normal((T, d_model)) * 1.0).astype(np.float32)

    # 1) staged decomposition == fused expert FFN
    e = weights.routed[0]
    x = rmsnorm(h1, weights.gamma)
    fused = expert_ffn(x, e.wg, e.wu, e.wd)
    staged = down_proj(gate_up_swiglu(x, e.wg, e.wu), e.wd)
    assert np.allclose(fused, staged, atol=1e-5), "staged != fused"

    # 2) router determinism + shape
    ids, gw = route_topk(x, weights.w_router, top_k)
    assert ids.shape == (T, top_k) and gw.shape == (T, top_k)
    assert np.allclose(gw.sum(axis=-1), 1.0, atol=1e-5), "topk weights not normalized"

    # 3) grouped (dispatch+combine) path == per-token reference
    ref = moe_layer(h1, weights, ids, gw, top_k=top_k)
    grp = moe_layer_grouped(h1, weights, ids, gw)
    assert np.allclose(ref, grp, atol=1e-4), f"grouped != reference (max {np.abs(ref-grp).max()})"

    # 4) residual sanity: zero weights -> out == h1 (gamma/eps don't matter when experts are 0)
    zero = MoELayerWeights(
        routed=[ExpertWeights(np.zeros((d_model, d_ffn), np.float32),
                              np.zeros((d_model, d_ffn), np.float32),
                              np.zeros((d_ffn, d_model), np.float32)) for _ in range(n_routed)],
        shared=[ExpertWeights(np.zeros((d_model, d_ffn), np.float32),
                              np.zeros((d_model, d_ffn), np.float32),
                              np.zeros((d_ffn, d_model), np.float32)) for _ in range(n_shared)],
        gamma=weights.gamma, w_router=weights.w_router,
    )
    out0 = moe_layer(h1, zero, ids, gw, top_k=top_k)
    assert np.allclose(out0, h1, atol=1e-6), "residual identity broken"

    print("ffn_reference self-test OK  "
          f"(T={T} d_model={d_model} d_ffn={d_ffn} n_routed={n_routed} top_k={top_k})")


if __name__ == "__main__":
    _self_test()
