"""Per-kernel golden cases for the Qwen3.6-27B TAPID port.

Each entry produces one `.tapidgold` file holding the kernel's inputs, its
weights, and the PyTorch-computed expected output. A CUDA unit test loads the
file, runs the WorkerOP body, and compares against `expected`.

The reference functions below are the EXECUTABLE SPEC of each kernel. If a TAPID
body disagrees with one of these, one of the two is wrong and the argument is
settled by reading this file, not by reading the kernel.

Two size tiers:
  tiny — small enough to commit; shapes chosen to exercise tiling edges
         (non-multiple-of-block dims, odd row counts).
  real — true Qwen3.6-27B widths. NOT committed: a single gate weight at real
         size is 5120*17408*4 = 356 MiB. Generate on the node with
         `python scripts/gen_golden.py --tier real`.

WEIGHT LAYOUT. Hugging Face stores projections as [out_features, in_features].
TAPID's GEMM bodies index B as K-major, i.e. [in, out] (see
`Wg[global_k * N + global_col]` in src/kernels/expert_ffn.cu). Every weight in a
golden case is stored ALREADY TRANSPOSED into TAPID's k-major layout under a
`*_kmajor` name, and the original HF-layout tensor is stored beside it as
`*_hf`. The transpose is therefore explicit, inspectable, and independently
testable rather than an unwritten assumption in the loader.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Sequence

import torch

from .golden import randn, seeded, write_case


# ---------------------------------------------------------------------------
# Reference implementations — fp32 throughout, matching the reference's own
# accumulation policy. `mamba_ssm_dtype: float32` in the config makes fp32
# mandatory for the GDN path specifically.
# ---------------------------------------------------------------------------


def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    v = x.float()
    var = v.pow(2).mean(-1, keepdim=True)
    return v * torch.rsqrt(var + eps) * weight.float()


def ref_linear_kmajor(x: torch.Tensor, w_kmajor: torch.Tensor) -> torch.Tensor:
    """y = x @ W, with W already in TAPID k-major [in, out] layout."""
    return x.float() @ w_kmajor.float()


def ref_silu(x: torch.Tensor) -> torch.Tensor:
    return x.float() * torch.sigmoid(x.float())


def ref_gate_up_swiglu(x, wg_kmajor, wu_kmajor) -> torch.Tensor:
    return ref_silu(ref_linear_kmajor(x, wg_kmajor)) * ref_linear_kmajor(x, wu_kmajor)


def ref_down_accum(h, wd_kmajor, residual) -> torch.Tensor:
    """MLP down projection FUSED with the residual add (contract section 5).

    The body reads the residual as ctx.in(1) (the SOP source) and ADDS it. A body
    that forgets the add produces plausible-but-wrong output, so this case exists
    specifically to catch a dropped residual.
    """
    return residual.float() + ref_linear_kmajor(h, wd_kmajor)


def ref_embed_lookup(table: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    return table.float()[token_ids.long()]


def ref_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    """RoPE applied to only the FIRST `rotary_dim` of each head's channels.

    Qwen3.6-27B sets partial_rotary_factor=0.25 with head_dim=256, so only 64
    channels rotate and the remaining 192 pass through untouched. Rotating the
    full head is the classic silent error here.
    """
    x = x.float()
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    out_rot = x_rot * cos + rotated * sin
    return torch.cat((out_rot, x_pass), dim=-1)


def ref_qk_norm_rope(q, k, q_w, k_w, cos, sin, eps, rotary_dim):
    q = ref_rms_norm(q, q_w, eps)
    k = ref_rms_norm(k, k_w, eps)
    return ref_partial_rope(q, cos, sin, rotary_dim), ref_partial_rope(k, cos, sin, rotary_dim)


def ref_causal_gqa(q, k, v, n_q_heads: int, n_kv_heads: int) -> torch.Tensor:
    """Causal grouped-query attention prefill. q/k/v are [rows, heads*dim].

    Softmax in fp32. Returns [rows, n_q_heads*head_dim].
    """
    rows = q.shape[0]
    head_dim = q.shape[1] // n_q_heads
    qh = q.float().view(rows, n_q_heads, head_dim).transpose(0, 1)      # [H, R, D]
    kh = k.float().view(rows, n_kv_heads, head_dim).transpose(0, 1)     # [Hkv, R, D]
    vh = v.float().view(rows, n_kv_heads, head_dim).transpose(0, 1)

    repeat = n_q_heads // n_kv_heads
    kh = kh.repeat_interleave(repeat, dim=0)
    vh = vh.repeat_interleave(repeat, dim=0)

    scores = (qh @ kh.transpose(-1, -2)) / (head_dim ** 0.5)
    mask = torch.triu(torch.full((rows, rows), float("-inf")), diagonal=1)
    scores = scores + mask
    probs = torch.softmax(scores, dim=-1)
    out = probs @ vh                                                     # [H, R, D]
    return out.transpose(0, 1).reshape(rows, n_q_heads * head_dim)


def ref_swish_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """output_gate_type: "swish" — x * silu(gate)."""
    return x.float() * ref_silu(gate)


def ref_causal_depthwise_conv_silu(x: torch.Tensor, w: torch.Tensor, width: int):
    """Causal depthwise conv1d over the sequence axis, then SiLU.

    x is [rows, channels]; w is [channels, width]. Position t sees only
    t-width+1 .. t, zero-padded at the start. Getting the causality direction
    backwards is invisible in aggregate statistics but destroys the model.
    """
    rows, channels = x.shape
    xf = x.float()
    out = torch.zeros(rows, channels, dtype=torch.float32)
    for tap in range(width):
        shift = width - 1 - tap
        if shift == 0:
            contrib = xf
        else:
            contrib = torch.cat((torch.zeros(shift, channels), xf[:-shift]), dim=0)
        out += contrib * w.float()[:, tap]
    return ref_silu(out)


def ref_gdn_gate_norm(x, weight, v_heads, v_head_dim, eps: float) -> torch.Tensor:
    """Per-head RMSNorm + SiLU gate. Matches vLLM RMSNormGated(normalized_shape=128)."""
    rows = x.shape[0]
    v_dim = v_heads * v_head_dim
    s = x[:, :v_dim].float().reshape(rows, v_heads, v_head_dim)
    z = x[:, v_dim:2*v_dim].float().reshape(rows, v_heads, v_head_dim)
    w = weight.float().reshape(v_heads, v_head_dim)
    var = s.pow(2).mean(-1, keepdim=True)
    normed = s * torch.rsqrt(var + eps) * w
    return (normed * (z * torch.sigmoid(z))).reshape(rows, v_dim)


# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

TINY = dict(
    rows=37,            # deliberately not a multiple of any block dim
    hidden=128,
    intermediate=256,
    vocab=512,
    n_q_heads=6,
    n_kv_heads=2,
    head_dim=32,
    rotary_dim=8,       # head_dim // 4, mirroring partial_rotary_factor=0.25
    lin_channels=160,
    conv_width=4,
    eps=1e-6,
    # Gated DeltaNet head structure. `lin_channels` is the CONSEQUENCE of these,
    # not an independent knob: the GDN conv runs over
    #   conv_dim = 2*(k_heads*k_head_dim) + v_heads*v_head_dim
    #            = 2*(2*16) + 6*16 = 160.
    # The v:k head ratio is 3:1 here, matching the real model's 48:16.
    lin_k_heads=2,
    lin_v_heads=6,
    lin_k_head_dim=16,
    lin_v_head_dim=16,
)

REAL = dict(
    rows=256,
    hidden=5120,
    intermediate=17408,
    vocab=248320,
    n_q_heads=24,
    n_kv_heads=4,
    head_dim=256,
    rotary_dim=64,
    lin_channels=10240,
    conv_width=4,
    eps=1e-6,
    # 2*(16*128) + 48*128 = 4096 + 6144 = 10240 == lin_channels above.
    lin_k_heads=16,
    lin_v_heads=48,
    lin_k_head_dim=128,
    lin_v_head_dim=128,
)


def _check_conv_dim(name: str, d: Mapping) -> None:
    """`lin_channels` must equal the GDN conv width the head dims imply.

    They are stated twice (once flat for the conv/gate cases, once structured for
    the scan) and a silent disagreement would size the conv golden and the scan
    golden differently for the same tier.
    """
    want = 2 * d["lin_k_heads"] * d["lin_k_head_dim"] + d["lin_v_heads"] * d["lin_v_head_dim"]
    if d["lin_channels"] != want:
        raise ValueError(
            f"{name}: lin_channels={d['lin_channels']} but the GDN head dims imply "
            f"2*({d['lin_k_heads']}*{d['lin_k_head_dim']}) + "
            f"{d['lin_v_heads']}*{d['lin_v_head_dim']} = {want}"
        )


_check_conv_dim("TINY", TINY)
_check_conv_dim("REAL", REAL)


def _rope_tables(rows: int, rotary_dim: int, seed: int):
    """cos/sin for the rotated half. Shapes broadcast against [rows, rotary_dim]."""
    pos = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    inv = 1.0 / (10_000_000.0 ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
    ang = pos * inv.unsqueeze(0)
    return torch.cat((ang.cos(), ang.cos()), dim=-1), torch.cat((ang.sin(), ang.sin()), dim=-1)


def case_rmsnorm(d) -> Dict[str, torch.Tensor]:
    x = randn((d["rows"], d["hidden"]), seed=101)
    w = randn((d["hidden"],), seed=102, scale=0.5) + 1.0
    eps = torch.tensor(d["eps"], dtype=torch.float32)
    return {"x": x, "weight": w, "eps": eps, "expected": ref_rms_norm(x, w, d["eps"])}


def case_dense_gemm(d) -> Dict[str, torch.Tensor]:
    k, n = d["hidden"], d["hidden"]
    x = randn((d["rows"], k), seed=201, scale=0.1)
    w_hf = randn((n, k), seed=202, scale=0.05)
    w_km = w_hf.t().contiguous()
    return {"x": x, "w_hf": w_hf, "w_kmajor": w_km, "expected": ref_linear_kmajor(x, w_km)}


def case_gateup_swiglu(d) -> Dict[str, torch.Tensor]:
    k, n = d["hidden"], d["intermediate"]
    x = randn((d["rows"], k), seed=301, scale=0.1)
    wg_hf = randn((n, k), seed=302, scale=0.05)
    wu_hf = randn((n, k), seed=303, scale=0.05)
    wg, wu = wg_hf.t().contiguous(), wu_hf.t().contiguous()
    return {
        "x": x, "wg_hf": wg_hf, "wu_hf": wu_hf,
        "wg_kmajor": wg, "wu_kmajor": wu,
        "expected": ref_gate_up_swiglu(x, wg, wu),
    }


def case_down_accum(d) -> Dict[str, torch.Tensor]:
    """The residual-fusion case. `sink_initial` is what the block already holds."""
    k, n = d["intermediate"], d["hidden"]
    h = randn((d["rows"], k), seed=401, scale=0.1)
    wd_hf = randn((n, k), seed=402, scale=0.05)
    wd = wd_hf.t().contiguous()
    residual = randn((d["rows"], n), seed=403, scale=1.0)
    return {
        "h": h, "wd_hf": wd_hf, "wd_kmajor": wd,
        # `residual` is what the body reads as ctx.in(1) (the SOP source).
        # `sink_initial` is the same tensor under the pre-2026-08-05 name, kept
        # so the runner can bind either convention while the core change lands.
        "residual": residual,
        "sink_initial": residual,
        # A body that DROPS the residual add produces this instead:
        "expected_if_overwrite_bug": ref_linear_kmajor(h, wd),
        "expected": ref_down_accum(h, wd, residual),
    }


def case_embed_lookup(d) -> Dict[str, torch.Tensor]:
    table = randn((d["vocab"], d["hidden"]), seed=501, scale=0.02)
    ids = torch.randint(0, d["vocab"], (d["rows"],), generator=seeded(502), dtype=torch.int32)
    return {"table": table, "token_ids": ids, "expected": ref_embed_lookup(table, ids)}


def case_qk_norm_rope(d) -> Dict[str, torch.Tensor]:
    qd = d["n_q_heads"] * d["head_dim"]
    kd = d["n_kv_heads"] * d["head_dim"]
    q = randn((d["rows"], qd), seed=601, scale=0.5)
    k = randn((d["rows"], kd), seed=602, scale=0.5)
    q_w = randn((d["head_dim"],), seed=603, scale=0.1) + 1.0
    k_w = randn((d["head_dim"],), seed=604, scale=0.1) + 1.0
    cos, sin = _rope_tables(d["rows"], d["rotary_dim"], seed=605)

    qv = q.view(d["rows"], d["n_q_heads"], d["head_dim"])
    kv = k.view(d["rows"], d["n_kv_heads"], d["head_dim"])
    cos_b, sin_b = cos.unsqueeze(1), sin.unsqueeze(1)
    q_out, k_out = ref_qk_norm_rope(qv, kv, q_w, k_w, cos_b, sin_b, d["eps"], d["rotary_dim"])
    return {
        "q": q, "k": k, "q_norm_weight": q_w, "k_norm_weight": k_w,
        "cos": cos, "sin": sin,
        "rotary_dim": torch.tensor(d["rotary_dim"], dtype=torch.int32),
        "eps": torch.tensor(d["eps"], dtype=torch.float32),
        "expected_q": q_out.reshape(d["rows"], qd),
        "expected_k": k_out.reshape(d["rows"], kd),
    }


def case_full_attn_prefill(d) -> Dict[str, torch.Tensor]:
    qd = d["n_q_heads"] * d["head_dim"]
    kd = d["n_kv_heads"] * d["head_dim"]
    q = randn((d["rows"], qd), seed=701, scale=0.3)
    k = randn((d["rows"], kd), seed=702, scale=0.3)
    v = randn((d["rows"], kd), seed=703, scale=0.3)
    return {
        "q": q, "k": k, "v": v,
        "n_q_heads": torch.tensor(d["n_q_heads"], dtype=torch.int32),
        "n_kv_heads": torch.tensor(d["n_kv_heads"], dtype=torch.int32),
        "expected": ref_causal_gqa(q, k, v, d["n_q_heads"], d["n_kv_heads"]),
    }


def case_attn_out_gate(d) -> Dict[str, torch.Tensor]:
    qd = d["n_q_heads"] * d["head_dim"]
    x = randn((d["rows"], qd), seed=801, scale=0.5)
    gate = randn((d["rows"], qd), seed=802, scale=0.5)
    return {"x": x, "gate": gate, "expected": ref_swish_gate(x, gate)}


def case_gdn_conv_silu(d) -> Dict[str, torch.Tensor]:
    x = randn((d["rows"], d["lin_channels"]), seed=901, scale=0.3)
    w = randn((d["lin_channels"], d["conv_width"]), seed=902, scale=0.3)
    return {
        "x": x, "conv_weight": w,
        "width": torch.tensor(d["conv_width"], dtype=torch.int32),
        "expected": ref_causal_depthwise_conv_silu(x, w, d["conv_width"]),
    }


def case_gdn_gate_norm(d) -> Dict[str, torch.Tensor]:
    nv = d["lin_v_heads"]
    dv = d["lin_v_head_dim"]
    v_dim = nv * dv
    scan_out = randn((d["rows"], v_dim), seed=1001, scale=0.4)
    z = randn((d["rows"], v_dim), seed=1002, scale=0.4)
    w = randn((v_dim,), seed=1003, scale=0.1) + 1.0
    # Pipeline format [scan_out | z], plus tail [NV | DV] for kernel dim discovery
    tail = torch.tensor([float(nv), float(dv)], dtype=torch.float32).unsqueeze(0).expand(d["rows"], 2)
    x = torch.cat([scan_out, z, tail], dim=-1)
    return {
        "x": x, "weight": w,
        "eps": torch.tensor(d["eps"], dtype=torch.float32),
        "expected": ref_gdn_gate_norm(x, w, nv, dv, d["eps"]),
    }


def case_lm_head(d) -> Dict[str, torch.Tensor]:
    x = randn((d["rows"], d["hidden"]), seed=1101, scale=0.1)
    w_hf = randn((d["vocab"], d["hidden"]), seed=1102, scale=0.02)
    w_km = w_hf.t().contiguous()
    return {"x": x, "w_hf": w_hf, "w_kmajor": w_km, "expected": ref_linear_kmajor(x, w_km)}


def case_gdn_scan(d) -> Dict[str, torch.Tensor]:
    """Gated DeltaNet recurrence — analytic reference, pipeline format.

    Recurrence: S_h = g_h*S_h + v_h⊗k_h, o_h = beta_h*(S_h@q_h).
    q/k at k_heads width; GQA repeat_interleave inside recurrence.
    Input/output match the pipeline format with tail dims.
    """
    nk = d["lin_k_heads"]; nv = d["lin_v_heads"]
    dk = d["lin_k_head_dim"]; dv = d["lin_v_head_dim"]
    qkv_dim = nk*dk + nk*dk + nv*dv
    v_dim = nv * dv; gqa = nv // nk; rows = d["rows"]

    q_n = randn((rows, nk*dk), seed=820001, scale=0.3)
    k_n = randn((rows, nk*dk), seed=820002, scale=0.3)
    v   = randn((rows, nv*dv), seed=820003, scale=0.3)
    z   = randn((rows, v_dim), seed=820004, scale=0.3)
    g   = randn((rows, nv), seed=820005, scale=1.0)
    beta = torch.sigmoid(randn((rows, nv), seed=820006))

    dim_tail = torch.tensor([float(nk), float(dk), float(nv), float(dv)],
                            dtype=torch.float32).unsqueeze(0).expand(rows, 4)
    x = torch.cat([torch.cat([q_n, k_n, v], dim=-1), z, g, beta, dim_tail], dim=-1)

    qr = q_n.float().reshape(rows, nk, dk)
    kr = k_n.float().reshape(rows, nk, dk)
    vr = v.float().reshape(rows, nv, dv)
    state = torch.zeros(nv, dv, dv, dtype=torch.float32)
    scan = torch.zeros(rows, nv, dv, dtype=torch.float32)
    for t in range(rows):
        for h in range(nv):
            kh = h // gqa
            state[h] = g[t, h] * state[h] + torch.outer(vr[t, h], kr[t, kh])
            scan[t, h] = beta[t, h] * (state[h] @ qr[t, kh])

    return {"x": x, "expected": torch.cat([scan.reshape(rows, v_dim), z], dim=-1)}


def case_gdn_scan_decode(d) -> Dict[str, torch.Tensor]:
    """GdnScan decode/prefix: M=1 + non-zero initial state."""
    nk = d["lin_k_heads"]; nv = d["lin_v_heads"]
    dk = d["lin_k_head_dim"]; dv = d["lin_v_head_dim"]
    qkv_dim = nk*dk + nk*dk + nv*dv; v_dim = nv * dv
    gqa = nv // nk; rows = 1  # single token

    q_n = randn((rows, nk*dk), seed=821001, scale=0.3)
    k_n = randn((rows, nk*dk), seed=821002, scale=0.3)
    v   = randn((rows, nv*dv), seed=821003, scale=0.3)
    z   = randn((rows, v_dim), seed=821004, scale=0.3)
    g   = randn((rows, nv), seed=821005, scale=1.0)
    beta = torch.sigmoid(randn((rows, nv), seed=821006))
    init_s = randn((nv, dv, dv), seed=821007, scale=0.1)  # initial state

    dim_tail = torch.tensor([float(nk), float(dk), float(nv), float(dv)],
                            dtype=torch.float32).unsqueeze(0).expand(rows, 4)
    x = torch.cat([torch.cat([q_n, k_n, v], dim=-1), z, g, beta, dim_tail], dim=-1)

    # Recurrence with initial state
    qr = q_n.float().reshape(rows, nk, dk)
    kr = k_n.float().reshape(rows, nk, dk)
    vr = v.float().reshape(rows, nv, dv)
    state = init_s.float().clone()
    scan = torch.zeros(rows, nv, dv, dtype=torch.float32)
    for t in range(rows):
        for h in range(nv):
            kh = h // gqa
            state[h] = g[t, h] * state[h] + torch.outer(vr[t, h], kr[t, kh])
            scan[t, h] = beta[t, h] * (state[h] @ qr[t, kh])

    # Flatten initial state for in(1)
    init_flat = init_s.float().reshape(-1)  # [NV*DV*DV]

    return {
        "x": x,
        "init_state": init_flat,
        "expected": torch.cat([scan.reshape(rows, v_dim), z], dim=-1),
    }


def ref_softplus(x):
    return torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x)))


def case_gdn_input_proj(d) -> Dict[str, torch.Tensor]:
    """Fused qkvz + ba projection. Two GEMMs, one stage."""
    nk = d["lin_k_heads"]; nv = d["lin_v_heads"]
    dk = d["lin_k_head_dim"]; dv = d["lin_v_head_dim"]
    qkv_dim = nk*dk + nk*dk + nv*dv
    qkvz_dim = qkv_dim + nv*dv
    ba_dim = 2 * nv
    x_raw = randn((d["rows"], d["hidden"]), seed=830001, scale=0.1)
    w_q_hf = randn((qkvz_dim, d["hidden"]), seed=830002, scale=0.05)
    w_b_hf = randn((ba_dim, d["hidden"]), seed=830003, scale=0.05)
    # Tail [QKVZ_DIM | BA_DIM] so kernel can detect split point
    tail = torch.tensor([float(qkvz_dim), float(ba_dim)], dtype=torch.float32).unsqueeze(0).expand(d["rows"], 2)
    x = torch.cat([x_raw, tail], dim=-1)
    return {
        "x": x,
        "w_qkvz_kmajor": w_q_hf.t().contiguous(),
        "w_ba_kmajor": w_b_hf.t().contiguous(),
        "expected": torch.cat([
            x_raw.float() @ w_q_hf.t().float(),
            x_raw.float() @ w_b_hf.t().float(),
        ], dim=-1),
    }


def case_gdn_scan_prep(d) -> Dict[str, torch.Tensor]:
    """L2-norm q/k + compute g,beta. Prep stage before GdnScan."""
    nk = d["lin_k_heads"]; nv = d["lin_v_heads"]
    dk = d["lin_k_head_dim"]; dv = d["lin_v_head_dim"]
    qkv_dim = nk*dk + nk*dk + nv*dv
    v_dim = nv * dv; ba_dim = 2 * nv; rows = d["rows"]; eps = d["eps"]
    conv_qkv = randn((rows, qkv_dim), seed=840001, scale=0.3)
    z  = randn((rows, v_dim), seed=840002, scale=0.3)
    ba = randn((rows, ba_dim), seed=840003, scale=0.3)
    A_log = randn((nv,), seed=840004); dt_bias = randn((nv,), seed=840005)
    # Tail [NK | DK | NV | DV] so kernel can detect dims at runtime
    tail = torch.tensor([float(nk), float(dk), float(nv), float(dv)],
                        dtype=torch.float32).unsqueeze(0).expand(rows, 4)
    x = torch.cat([conv_qkv, z, ba, tail], dim=-1)
    q = conv_qkv[:, :nk*dk].float().reshape(rows, nk, dk)
    k = conv_qkv[:, nk*dk:2*nk*dk].float().reshape(rows, nk, dk)
    v = conv_qkv[:, 2*nk*dk:].float()
    q_n = (q / torch.sqrt((q * q).sum(-1, keepdim=True) + eps)).reshape(rows, nk*dk)
    k_n = (k / torch.sqrt((k * k).sum(-1, keepdim=True) + eps)).reshape(rows, nk*dk)
    g = -torch.exp(A_log.float()) * ref_softplus(ba[:, nv:].float() + dt_bias.float())
    beta = torch.sigmoid(ba[:, :nv].float())
    dim_tail = torch.tensor([float(nk), float(dk), float(nv), float(dv)],
                            dtype=torch.float32).unsqueeze(0).expand(rows, 4)
    return {
        "x": x,
        "A_log": A_log.expand(rows, nv).contiguous(),
        "dt_bias": dt_bias.expand(rows, nv).contiguous(),
        "expected": torch.cat([torch.cat([q_n, k_n, v], dim=-1), z, g, beta, dim_tail], dim=-1),
    }


def case_out_proj_accum(d) -> Dict[str, torch.Tensor]:
    """OutProjAccum: DenseGemm [V_DIM→hidden] + residual add."""
    nv = d["lin_v_heads"]; dv = d["lin_v_head_dim"]
    v_dim = nv * dv; hidden = d["hidden"]
    h = randn((d["rows"], v_dim), seed=850001, scale=0.1)
    w_hf = randn((hidden, v_dim), seed=850002, scale=0.05)   # [out, in]
    w_km = w_hf.t().contiguous()                              # [v_dim, hidden]
    residual = randn((d["rows"], hidden), seed=850003, scale=1.0)
    # Pad BOTH to max(v_dim, hidden) so ctx.in_stride matches
    k_pad = max(v_dim, hidden)
    h_pad = torch.cat([h, torch.zeros(d["rows"], k_pad - v_dim)], dim=-1) if k_pad > v_dim else h
    r_pad = torch.cat([residual, torch.zeros(d["rows"], k_pad - hidden)], dim=-1) if k_pad > hidden else residual
    return {
        "h": h_pad, "residual": r_pad,
        "wd_hf": w_hf, "wd_kmajor": w_km,
        "expected": residual.float() + (h.float() @ w_km.float()),
    }


def case_example_scale(d) -> Dict[str, torch.Tensor]:
    """Template case for the kernel-dev harness — NOT part of the model.

    Exists so `scripts/kdev.sh example_scale` works end-to-end on a fresh
    checkout and an intern can see the whole loop green before writing a real
    kernel. y = x * weight, broadcast over columns.
    """
    x = randn((d["rows"], d["hidden"]), seed=9001)
    w = randn((d["hidden"],), seed=9002, scale=0.5) + 1.0
    return {"x": x, "weight": w, "expected": x.float() * w.float()}


CASES: "Dict[str, Callable[[Mapping], Dict[str, torch.Tensor]]]" = {
    "example_scale": case_example_scale,
    "rmsnorm": case_rmsnorm,
    "dense_gemm": case_dense_gemm,
    "gateup_swiglu": case_gateup_swiglu,
    "down_accum": case_down_accum,
    "embed_lookup": case_embed_lookup,
    "qk_norm_rope": case_qk_norm_rope,
    "full_attn_prefill": case_full_attn_prefill,
    "attn_out_gate": case_attn_out_gate,
    "gdn_conv_silu": case_gdn_conv_silu,
    "gdn_gate_norm": case_gdn_gate_norm,
    "lm_head": case_lm_head,
    "gdn_scan": case_gdn_scan,
    "gdn_scan_decode": case_gdn_scan_decode,
    "gdn_input_proj": case_gdn_input_proj,
    "gdn_scan_prep": case_gdn_scan_prep,
    "out_proj_accum": case_out_proj_accum,
}

# Cases that cannot be produced analytically; excluded from the default sweep.
HF_BACKED = frozenset()  # (was {"gdn_scan"}, now analytic)

TIERS = {"tiny": TINY, "real": REAL}


# ---------------------------------------------------------------------------
# Case resolution — shipped cases plus whatever the developer dropped in
#
# CASES above is the model port's own set and is NOT a registry every kernel
# author edits. A new kernel's golden goes in a module under
# `cases_dev/` (or any importable module named with --module), and is merged
# here. Same drop-in shape as tests/qwen27b_ops/*.cu on the C++ side.
# ---------------------------------------------------------------------------

def resolve_cases(extra_modules: Sequence[str] = ()):
    """Return (cases, hf_backed) with dev modules merged over the shipped set.

    A dev case whose name collides with a shipped one is a hard error: silently
    shadowing `rmsnorm` would make `kdev.sh rmsnorm` green against the wrong
    reference.
    """
    from .cases_dev import discover

    dev_cases, dev_dims, dev_hf = discover(tuple(extra_modules))
    clash = sorted(set(dev_cases) & set(CASES))
    if clash:
        raise ValueError(
            f"dev case name(s) {clash} collide with shipped cases in golden_cases.py. "
            "Rename yours — a dev module may not shadow a model case."
        )
    merged = dict(CASES)
    merged.update(dev_cases)
    return merged, (HF_BACKED | dev_hf), dev_dims


def tier_dims(tier: str, extra_dims: Mapping = ()) -> Dict:
    """Tier dims with any dev EXTRA_DIMS for that tier merged in."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
    dims = dict(TIERS[tier])
    for key, value in dict(extra_dims).get(tier, {}).items():
        if key in dims:
            raise ValueError(
                f"dev EXTRA_DIMS redefines {tier} dim {key!r} (shipped value {dims[key]!r}). "
                "Adding a dim is supported; changing one is not — other cases depend on it."
            )
        dims[key] = value
    return dims


def generate(out_dir: str, tier: str = "tiny", names: Sequence[str] = (),
             extra_modules: Sequence[str] = ()) -> Sequence[str]:
    """Write the requested cases; returns the paths written."""

    cases, hf_backed, dev_dims = resolve_cases(extra_modules)
    dims = tier_dims(tier, dev_dims)
    selected = list(names) if names else [n for n in cases if n not in hf_backed]

    written = []
    for name in selected:
        if name not in cases:
            raise ValueError(f"unknown case {name!r}; expected one of {sorted(cases)}")
        path = f"{out_dir}/{tier}/{name}.tapidgold"
        write_case(path, cases[name](dims))
        written.append(path)
    return written
