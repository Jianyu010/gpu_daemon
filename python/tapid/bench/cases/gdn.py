"""Qwen3.6-27B GDN LinearMixer SOP — full 7-stage pipeline test (pdev.sh).

The GDN SOP (tests/qwen27b_sops/gdn_sop.cu, registered "qwen27b_gdn") runs
RMSNorm -> in_proj -> conv+silu -> scan_prep -> scan -> gate_norm ->
out_proj+residual. The bodies hardcode the real 27B dims (QKV_DIM=10240, ...),
so this case uses the REAL tier shapes regardless of the scaffold's tiny
defaults; the SOP's own tile params already match.

Weights are synthetic, stage-packed into ONE expert slot. The scheduler stamps
wt[wi] = expert_head + wi*stride with stride = inner_K * cols per stage, so
EVERY stage's wt[0] lands at offset 0. We exploit that by filling offset 0
with ONE constant shared by all six weight-carrying stages' first weight, and
placing each stage's wt[1] at its own stride offset (w_ba at stage-1's stride,
dt_bias at stage-3's stride). The oracle is the same math, run in torch.

Run: ./scripts/pdev.sh gdn
"""

from __future__ import annotations

import math

import torch

from ..abi import DTYPE_F32
from ..case import Case

# ---- Real GDN widths (kernels + SOP tile params hardcode these) ----
HIDDEN = 5120
QKV_DIM = 10240
V_DIM = 6144
BA_DIM = 96
QKVZ_DIM = QKV_DIM + V_DIM           # 16384
S1_OUT = QKVZ_DIM + BA_DIM           # 16480
S3_OUT = S1_OUT + 4                  # 16484  (+tail NK|DK|NV|DV)
NK, DK, NV, DV = 16, 128, 48, 128
GQA = NV // NK
EPS = 1e-6

ROWS = 16

# ---- StagePacked weight layout inside the one expert slot ----
# wt[wi] = expert_head + wi * stride, stride = inner_K * cols (per stage).
S1_STRIDE = HIDDEN * S1_OUT          # stage 1 (GdnInputProj) wt[1] offset
S3_STRIDE = S1_OUT * S3_OUT          # stage 3 (GdnScanPrep)  wt[1] offset
W_QKVZ_ELEMS = HIDDEN * QKVZ_DIM     # widest wt[0] read (w_qkvz [5120,16384])
W_BA_ELEMS = HIDDEN * BA_DIM
POOL_ELEMS = S3_STRIDE + NV          # room for dt_bias at S3_STRIDE

# One constant serves every stage's wt[0] (they all read offset 0). Small so the
# projections do not blow up: RmsNorm scale, conv, A_log, gate scale and out_proj
# are all this value. wt[1] slots are independent, so w_ba/dt_bias may differ.
W0 = 0.01
W_BA = 0.02
DT_BIAS = 0.01


def _softplus(x):
    return torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))


def _weights() -> "dict[str, torch.Tensor]":
    """The weight tensors, matching the pool layout in _stage_weights."""
    return {
        "rms": torch.full((HIDDEN,), W0),
        "w_qkvz": torch.full((HIDDEN, QKVZ_DIM), W0),
        "w_ba": torch.full((HIDDEN, BA_DIM), W_BA),
        "conv": torch.full((QKV_DIM, 4), W0),
        "A_log": torch.full((NV,), W0),
        "dt_bias": torch.full((NV,), DT_BIAS),
        "gate": torch.full((V_DIM,), W0),
        "wd": torch.full((V_DIM, HIDDEN), W0),
    }


def ref_gdn_layer(x: torch.Tensor, w: "dict[str, torch.Tensor]") -> torch.Tensor:
    """Full 7-stage GDN branch. x is [rows, HIDDEN]; returns [rows, HIDDEN]."""
    rows = x.shape[0]

    # stage 0: RMSNorm (RmsNormBody)
    h0 = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w["rms"]

    # stage 1: fused in_proj qkvz + ba (GdnInputProjBody, two kmajor GEMMs)
    qkvz = h0 @ w["w_qkvz"]                       # [rows, QKVZ_DIM]
    ba = h0 @ w["w_ba"]                           # [rows, BA_DIM]
    h1 = torch.cat([qkvz, ba], dim=-1)            # [rows, S1_OUT]

    # stage 2: causal depthwise conv1d(w=4)+SiLU on the qkv prefix, z/ba pass
    qkv = h1[:, :QKV_DIM]
    z = h1[:, QKV_DIM:QKV_DIM + V_DIM]
    ba2 = h1[:, QKV_DIM + V_DIM:]
    cv = torch.zeros(rows, QKV_DIM, dtype=torch.float32)
    for tap in range(4):
        shift = 3 - tap
        contrib = (qkv if shift == 0 else
                   torch.cat([torch.zeros(shift, QKV_DIM), qkv[:-shift]], dim=0))
        cv += contrib * w["conv"][:, tap]
    conv = cv * torch.sigmoid(cv)
    h2 = torch.cat([conv, z, ba2], dim=-1)        # [rows, S1_OUT]

    # stage 3: scan prep — L2-norm q/k, g/beta, tail dims (GdnScanPrepBody)
    q = h2[:, :NK * DK].reshape(rows, NK, DK)
    k = h2[:, NK * DK:2 * NK * DK].reshape(rows, NK, DK)
    v = h2[:, 2 * NK * DK:QKV_DIM]
    ba3 = h2[:, QKV_DIM + V_DIM:]
    q_n = (q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + EPS)).reshape(rows, NK * DK)
    k_n = (k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + EPS)).reshape(rows, NK * DK)
    g = -torch.exp(w["A_log"]) * _softplus(ba3[:, NV:] + w["dt_bias"])
    beta = torch.sigmoid(ba3[:, :NV])
    tail = torch.tensor([NK, DK, NV, DV], dtype=torch.float32).expand(rows, 4)
    h3 = torch.cat([q_n, k_n, v, z, g, beta, tail], dim=-1)   # [rows, S3_OUT]

    # stage 4: gated delta recurrence (GdnScanBody; q scaled by 1/sqrt(DK))
    qr = h3[:, :NK * DK].reshape(rows, NK, DK) * (1.0 / math.sqrt(DK))
    kr = h3[:, NK * DK:2 * NK * DK].reshape(rows, NK, DK)
    vr = h3[:, 2 * NK * DK:QKV_DIM].reshape(rows, NV, DV)
    g4 = h3[:, QKV_DIM + V_DIM:QKV_DIM + V_DIM + NV]
    be4 = h3[:, QKV_DIM + V_DIM + NV:QKV_DIM + V_DIM + 2 * NV]
    state = torch.zeros(NV, DV, DV, dtype=torch.float32)   # S[head][dv][dk]
    scan = torch.zeros(rows, NV, DV, dtype=torch.float32)
    for t in range(rows):
        for h in range(NV):
            kh = h // GQA
            s = state[h]
            s *= torch.exp(g4[t, h])
            kv = s @ kr[t, kh]                       # [DV]
            delta = (vr[t, h] - kv) * be4[t, h]      # [DV]
            s += torch.outer(delta, kr[t, kh])
            scan[t, h] = s @ qr[t, kh]               # [DV]
    h4 = torch.cat([scan.reshape(rows, V_DIM), z], dim=-1)   # [rows, 12288]

    # stage 5: per-head RMSNorm + SiLU(z) gate (GdnGateNormBody)
    s5 = h4[:, :V_DIM].reshape(rows, NV, DV)
    z5 = h4[:, V_DIM:2 * V_DIM].reshape(rows, NV, DV)
    rms = torch.sqrt(s5.pow(2).mean(-1, keepdim=True) + EPS)
    h5 = ((s5 / rms) * w["gate"].reshape(NV, DV) *
          (z5 * torch.sigmoid(z5))).reshape(rows, V_DIM)

    # stage 6: out_proj [V_DIM->HIDDEN] + residual (GdnOutProjAccumBody)
    return h5 @ w["wd"] + x


# ---- case plumbing ----

def _stage_weights(session) -> bool:
    """Allocate the expert pool in torch, fill the GDN layout, bind expert 0.

    Runs BEFORE LaunchAll: omni_entry is a persistent grid that would otherwise
    block the torch fill kernel forever (see runner.open_session_for)."""
    physical = session.gpu_ids[0]
    pool = torch.zeros(POOL_ELEMS, dtype=torch.float32, device=f"cuda:{physical}")
    pool[:W_QKVZ_ELEMS] = W0                # every stage's wt[0] (offset 0)
    pool[S1_STRIDE:S1_STRIDE + W_BA_ELEMS] = W_BA      # stage 1 wt[1]
    pool[S3_STRIDE:S3_STRIDE + NV] = DT_BIAS           # stage 3 wt[1]
    torch.cuda.synchronize(device=physical)
    session.bind_expert_pool(0, pool, [0], [0], dtype=DTYPE_F32)
    print(f"    (gdn: bound torch-owned pool {pool.numel() * 4 / (1 << 30):.2f} GiB, "
          f"expert 0 staged)")
    return True


def _make_input(case: Case):
    gen = torch.Generator().manual_seed(20260812)
    x = (torch.randn(case.rows, case.cols, generator=gen) * 0.1).float()
    return x.reshape(-1).tolist()


def _expect(case: Case, submitted):
    x = torch.tensor(submitted, dtype=torch.float32).reshape(case.rows, case.cols)
    out = ref_gdn_layer(x, _weights())
    return out.reshape(-1).tolist()


def build(abi):
    return [
        Case(
            name="gdn",
            blurb="Qwen3.6-27B GDN LinearMixer: 7-stage SOP end-to-end "
                  "(RMSNorm->in_proj->conv->prep->scan->gate->out_proj+residual)",
            nodes=["qwen27b_gdn"],
            rows=ROWS, cols=HIDDEN,
            expert_hint=0, tol=1e-2,
            setup=_stage_weights,
            make_input=_make_input,
            expect=_expect,
        ),
    ]
