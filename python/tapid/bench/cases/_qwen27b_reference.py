"""NumPy reference mixers for compositional reduced-width pipeline tests."""

from __future__ import annotations

import math


def as_numpy(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _silu(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    return x / (np.float32(1.0) + np.exp(-x))


def _softplus(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    return (np.log1p(np.exp(-np.abs(x))) +
            np.maximum(x, np.float32(0.0))).astype(np.float32)


def ref_gdn_prefill(x, packed):
    """Zero-state reduced Gated DeltaNet prefill for an arbitrary activation."""
    import numpy as np

    rows, hidden = 257, 128
    nk, dk, nv, dv, width = 2, 16, 6, 16, 4
    qkv, value, ba_dim = 2 * nk * dk + nv * dv, nv * dv, 2 * nv
    x = as_numpy(x)
    packed = as_numpy(packed).reshape(-1)
    if x.shape != (rows, hidden):
        raise ValueError(f"GDN input must have shape {(rows, hidden)}, got {x.shape}")

    off = 0
    rms_w = packed[off:off + hidden]; off += hidden
    qkvz_w = packed[off:off + hidden * (qkv + value)].reshape(
        hidden, qkv + value
    ); off += hidden * (qkv + value)
    ba_w = packed[off:off + hidden * ba_dim].reshape(hidden, ba_dim)
    off += hidden * ba_dim
    conv_w = packed[off:off + qkv * width].reshape(qkv, width)
    off += qkv * width
    a_log = packed[off:off + nv]; off += nv
    dt_bias = packed[off:off + nv]; off += nv
    gate_norm = packed[off:off + dv]; off += dv
    out_w = packed[off:off + value * hidden].reshape(value, hidden)

    mean_sq = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    norm = x * (np.float32(1.0) /
                np.sqrt(mean_sq + np.float32(1.0e-6))) * rms_w
    qkvz = norm @ qkvz_w
    ba = norm @ ba_w
    qkv_in, z = qkvz[:, :qkv], qkvz[:, qkv:]

    conv = np.zeros_like(qkv_in)
    for tap in range(width):
        shift = width - 1 - tap
        if shift == 0:
            conv += qkv_in * conv_w[:, tap]
        else:
            conv[shift:] += qkv_in[:-shift] * conv_w[:, tap]
    conv = _silu(conv)

    q = conv[:, :nk * dk].reshape(rows, nk, dk)
    k = conv[:, nk * dk:2 * nk * dk].reshape(rows, nk, dk)
    v = conv[:, 2 * nk * dk:].reshape(rows, nv, dv)
    q *= np.float32(1.0) / np.sqrt(
        np.sum(q * q, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)
    )
    k *= np.float32(1.0) / np.sqrt(
        np.sum(k * k, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)
    )

    b, a = np.split(ba, 2, axis=1)
    g = -np.exp(a_log) * _softplus(a + dt_bias)
    beta = np.float32(1.0) / (np.float32(1.0) + np.exp(-b))
    q = np.repeat(q, nv // nk, axis=1)
    k = np.repeat(k, nv // nk, axis=1)

    state = np.zeros((nv, dv, dk), dtype=np.float32)
    scan = np.empty((rows, nv, dv), dtype=np.float32)
    q_scale = np.float32(1.0 / math.sqrt(dk))
    for row in range(rows):
        state *= np.exp(g[row]).reshape(nv, 1, 1)
        kv_mem = np.einsum("hdk,hk->hd", state, k[row], optimize=False)
        delta = (v[row] - kv_mem) * beta[row].reshape(nv, 1)
        state += np.einsum("hd,hk->hdk", delta, k[row], optimize=False)
        scan[row] = np.einsum(
            "hdk,hk->hd", state, q[row] * q_scale, optimize=False
        )

    scan *= np.float32(1.0) / np.sqrt(
        np.mean(scan * scan, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)
    )
    gated = (scan * gate_norm.reshape(1, 1, dv)).reshape(rows, value) * _silu(z)
    return (gated @ out_w + x).astype(np.float32)


def _rope(x):
    import numpy as np

    rows, rotary, theta = 257, 8, np.float32(10_000_000.0)
    x_rot, x_pass = x[..., :rotary], x[..., rotary:]
    x1, x2 = np.split(x_rot, 2, axis=-1)
    rotated = np.concatenate((-x2, x1), axis=-1)
    pos = np.arange(rows, dtype=np.float32)
    powers = np.arange(0, rotary, 2, dtype=np.float32) / np.float32(rotary)
    inv = np.float32(1.0) / np.power(theta, powers)
    angles = pos[:, None] * inv[None, :]
    cos = np.concatenate((np.cos(angles), np.cos(angles)), axis=1)[:, None, :]
    sin = np.concatenate((np.sin(angles), np.sin(angles)), axis=1)[:, None, :]
    return np.concatenate((x_rot * cos + rotated * sin, x_pass), axis=-1)


def ref_fa_prefill(x, packed):
    """Reduced causal grouped-query FullAttention for an arbitrary activation."""
    import numpy as np

    rows, hidden, nq, nkv, hd = 257, 128, 6, 2, 32
    q_dim, kv_dim = nq * hd, nkv * hd
    x = as_numpy(x)
    packed = as_numpy(packed).reshape(-1)
    if x.shape != (rows, hidden):
        raise ValueError(f"FA input must have shape {(rows, hidden)}, got {x.shape}")

    off = 0
    rms_w = packed[off:off + hidden]; off += hidden
    wq = packed[off:off + hidden * (2 * q_dim)].reshape(hidden, 2 * q_dim)
    off += hidden * (2 * q_dim)
    wk = packed[off:off + hidden * kv_dim].reshape(hidden, kv_dim)
    off += hidden * kv_dim
    wv = packed[off:off + hidden * kv_dim].reshape(hidden, kv_dim)
    off += hidden * kv_dim
    q_norm = packed[off:off + hd]; off += hd
    k_norm = packed[off:off + hd]; off += hd
    wo = packed[off:off + q_dim * hidden].reshape(q_dim, hidden)

    mean_sq = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    norm = x * (np.float32(1.0) /
                np.sqrt(mean_sq + np.float32(1.0e-6))) * rms_w
    q_gate, k, v = norm @ wq, norm @ wk, norm @ wv
    q, gate = q_gate[:, :q_dim], q_gate[:, q_dim:]

    q = q.reshape(rows, nq, hd)
    k = k.reshape(rows, nkv, hd)
    q *= (np.float32(1.0) / np.sqrt(
        np.mean(q * q, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)
    )) * q_norm
    k *= (np.float32(1.0) / np.sqrt(
        np.mean(k * k, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)
    )) * k_norm
    q = _rope(q)
    k = np.repeat(_rope(k), nq // nkv, axis=1)
    v = np.repeat(v.reshape(rows, nkv, hd), nq // nkv, axis=1)

    qh, kh, vh = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
    scores = (qh @ kh.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(hd))
    upper = np.triu_indices(rows, k=1)
    scores[:, upper[0], upper[1]] = -np.inf
    scores -= np.max(scores, axis=2, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=2, keepdims=True, dtype=np.float32)
    attn = (probs @ vh).transpose(1, 0, 2).reshape(rows, q_dim)
    out = attn * (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate)))
    return (out @ wo + x).astype(np.float32)
