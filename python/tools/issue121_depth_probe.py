"""issue #121 — where does the 64-layer BF16 error come from?

Runs the #116 Qwen cadence at several depths against THREE oracles and reports
absolute error, relative error and the activation magnitude at each depth:

  f32      the plain FP32 numpy reference (what the case ships today)
  bf16sim  the same reference with every SOP STAGE OUTPUT rounded to BF16,
           i.e. an oracle that pays exactly the storage rounding the BF16
           pipeline pays. If the GPU tracks THIS, the kernels are right and the
           error is the inherent cost of all-BF16 activation storage.

Reporting relative error matters: the residual stream itself grows with depth in
this cadence, so a constant absolute tolerance is not a fixed accuracy bar.

    PYTHONPATH=python python3 -m tools.issue121_depth_probe --gpus 0 \
        --depths 1,2,4,8,16,32,64 --dtypes f32,bf16
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from tapid.bench.abi import Abi, DTYPE_BF16, DTYPE_F32
from tapid.bench.case import Case
from tapid.bench.pipeline import Node, Pipeline, Repeat
from tapid.bench.runner import open_session_for
from tapid.bench.cases import fa, gdn
from tapid.bench.cases import qwen27b_sixty_four_layer as sixty
from tapid.bench.cases.gdn_mlp_layer import _mlp_weights
from tapid.bench.cases._qwen27b_reference import _silu, _softplus, _rope, as_numpy

ROWS, HIDDEN = gdn.ROWS, gdn.HIDDEN


# --- BF16 rounding ---------------------------------------------------------

def bf16(x):
    """Round-to-nearest-even f32 -> bf16 -> f32, elementwise (numpy)."""
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    bits = a.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((rounded & np.uint32(0xFFFF0000)).view(np.float32)).reshape(a.shape)


def ident(x):
    return np.asarray(x, dtype=np.float32)


# --- staged references (rounding hook `q` at every SOP stage output) --------

def ref_gdn(x, packed, q):
    rows, hidden = ROWS, HIDDEN
    nk, dk, nv, dv, width = 2, 16, 6, 16, 4
    qkv, value, ba_dim = 2 * nk * dk + nv * dv, nv * dv, 2 * nv
    x = as_numpy(x)
    packed = as_numpy(packed).reshape(-1)

    off = 0
    rms_w = packed[off:off + hidden]; off += hidden
    qkvz_w = packed[off:off + hidden * (qkv + value)].reshape(hidden, qkv + value)
    off += hidden * (qkv + value)
    ba_w = packed[off:off + hidden * ba_dim].reshape(hidden, ba_dim)
    off += hidden * ba_dim
    conv_w = packed[off:off + qkv * width].reshape(qkv, width); off += qkv * width
    a_log = packed[off:off + nv]; off += nv
    dt_bias = packed[off:off + nv]; off += nv
    gate_norm = packed[off:off + dv]; off += dv
    out_w = packed[off:off + value * hidden].reshape(value, hidden)

    # stage 0 RmsNorm
    mean_sq = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    norm = q(x * (np.float32(1.0) / np.sqrt(mean_sq + np.float32(1.0e-6))) * rms_w)
    # stage 1 GdnInputProj
    qkvz = q(norm @ qkvz_w)
    ba = q(norm @ ba_w)
    qkv_in, z = qkvz[:, :qkv], qkvz[:, qkv:]
    # stage 2 GdnConvSiLU
    conv = np.zeros_like(qkv_in)
    for tap in range(width):
        shift = width - 1 - tap
        if shift == 0:
            conv += qkv_in * conv_w[:, tap]
        else:
            conv[shift:] += qkv_in[:-shift] * conv_w[:, tap]
    conv = q(_silu(conv))
    # stage 3 GdnScanPrep
    qh = conv[:, :nk * dk].reshape(rows, nk, dk).copy()
    kh = conv[:, nk * dk:2 * nk * dk].reshape(rows, nk, dk).copy()
    v = conv[:, 2 * nk * dk:].reshape(rows, nv, dv).copy()
    qh *= np.float32(1.0) / np.sqrt(
        np.sum(qh * qh, axis=2, keepdims=True, dtype=np.float32) + np.float32(1.0e-6))
    kh *= np.float32(1.0) / np.sqrt(
        np.sum(kh * kh, axis=2, keepdims=True, dtype=np.float32) + np.float32(1.0e-6))
    b, a = np.split(ba, 2, axis=1)
    g = -np.exp(a_log) * _softplus(a + dt_bias)
    beta = np.float32(1.0) / (np.float32(1.0) + np.exp(-b))
    qh, kh, v = q(qh), q(kh), q(v)
    g, beta = q(g), q(beta)
    qh = np.repeat(qh, nv // nk, axis=1)
    kh = np.repeat(kh, nv // nk, axis=1)
    # stage 4 GdnScan (recurrence state stays FP32, as in gdn_scan.cu)
    state = np.zeros((nv, dv, dk), dtype=np.float32)
    scan = np.empty((rows, nv, dv), dtype=np.float32)
    q_scale = np.float32(1.0 / np.sqrt(np.float32(dk)))
    for row in range(rows):
        state *= np.exp(g[row]).reshape(nv, 1, 1)
        kv_mem = np.einsum("hdk,hk->hd", state, kh[row], optimize=False)
        delta = (v[row] - kv_mem) * beta[row].reshape(nv, 1)
        state += np.einsum("hd,hk->hdk", delta, kh[row], optimize=False)
        scan[row] = np.einsum("hdk,hk->hd", state, qh[row] * q_scale, optimize=False)
    scan = q(scan)
    # stage 5 GdnGateNorm
    scan = scan * (np.float32(1.0) / np.sqrt(
        np.mean(scan * scan, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6)))
    gated = q((scan * gate_norm.reshape(1, 1, dv)).reshape(rows, value) * _silu(z))
    # stage 6 OutProjAccum (+ residual)
    return q(gated @ out_w + x)


def ref_fa(x, packed, q):
    rows, hidden, nq, nkv, hd = ROWS, HIDDEN, 6, 2, 32
    q_dim, kv_dim = nq * hd, nkv * hd
    x = as_numpy(x)
    packed = as_numpy(packed).reshape(-1)

    off = 0
    rms_w = packed[off:off + hidden]; off += hidden
    wq = packed[off:off + hidden * (2 * q_dim)].reshape(hidden, 2 * q_dim)
    off += hidden * (2 * q_dim)
    wk = packed[off:off + hidden * kv_dim].reshape(hidden, kv_dim); off += hidden * kv_dim
    wv = packed[off:off + hidden * kv_dim].reshape(hidden, kv_dim); off += hidden * kv_dim
    q_norm = packed[off:off + hd]; off += hd
    k_norm = packed[off:off + hd]; off += hd
    wo = packed[off:off + q_dim * hidden].reshape(q_dim, hidden)

    # stage 0 RmsNorm
    mean_sq = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    norm = q(x * (np.float32(1.0) / np.sqrt(mean_sq + np.float32(1.0e-6))) * rms_w)
    # stage 1 QkvProj
    q_gate, k, v = q(norm @ wq), q(norm @ wk), q(norm @ wv)
    qq, gate = q_gate[:, :q_dim], q_gate[:, q_dim:]
    # stage 2 QkNormRope
    qq = qq.reshape(rows, nq, hd).copy()
    k = k.reshape(rows, nkv, hd).copy()
    qq *= (np.float32(1.0) / np.sqrt(
        np.mean(qq * qq, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6))) * q_norm
    k *= (np.float32(1.0) / np.sqrt(
        np.mean(k * k, axis=2, keepdims=True, dtype=np.float32) +
        np.float32(1.0e-6))) * k_norm
    qq = q(_rope(qq))
    k = q(np.repeat(_rope(k), nq // nkv, axis=1))
    v = np.repeat(v.reshape(rows, nkv, hd), nq // nkv, axis=1)
    # stage 3 FullAttnPrefill
    qh, kh, vh = qq.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
    scores = (qh @ kh.transpose(0, 2, 1)) * np.float32(1.0 / np.sqrt(np.float32(hd)))
    upper = np.triu_indices(rows, k=1)
    scores[:, upper[0], upper[1]] = -np.inf
    scores -= np.max(scores, axis=2, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=2, keepdims=True, dtype=np.float32)
    attn = (probs @ vh).transpose(1, 0, 2).reshape(rows, q_dim)
    out = q(attn * (np.float32(1.0) /
                    (np.float32(1.0) + np.exp(-gate))))
    # stage 4 FaOutProjAccum (+ residual)
    return q(out @ wo + x)


def ref_mlp(x, q, weights=None):
    scale, gate_w, up_w, down_w = weights if weights is not None else _mlp_weights()
    x = np.asarray(x, dtype=np.float32)
    mean_sq = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    norm = q(x * (np.float32(1.0) / np.sqrt(mean_sq + np.float32(1.0e-6))) * scale)
    gate, up = norm @ gate_w, norm @ up_w
    hidden = q((gate / (np.float32(1.0) + np.exp(-gate))) * up)
    return q(hidden @ down_w + x)


def model_weights(weight_dtype):
    """(gdn_packed, fa_packed, mlp_tuple), rounded to the bound weight storage."""
    r = bf16 if weight_dtype == "bf16" else ident
    return (r(as_numpy(gdn._golden()["packed_weights"]).reshape(-1)),
            r(as_numpy(fa._golden()["packed_weights"]).reshape(-1)),
            tuple(r(w) for w in _mlp_weights()))


def oracle(x0, depth, q, weights=None):
    """Apply `depth` layers of the cadence, returning every layer output."""
    gdn_packed, fa_packed, mlp = weights if weights is not None else model_weights("f32")
    x = q(as_numpy(x0).reshape(ROWS, HIDDEN))
    trace = []
    for layer in range(depth):
        if sixty._is_full_attention(layer):
            x = ref_mlp(ref_fa(x, fa_packed, q), q, mlp)
        else:
            x = ref_mlp(ref_gdn(x, gdn_packed, q), q, mlp)
        trace.append(x.copy())
    return trace


# --- program construction --------------------------------------------------

def nodes_for(depth):
    """The #116 cadence folded to `depth` layers (Repeat + flat 8-step tail)."""
    if depth % 4 == 0 and depth >= 8:
        groups = depth // 4
        base_tail = (groups - 1) * 4
        tail = []
        for d in range(4):
            layer = base_tail + d
            mixer = ("qwen27b_fa_e2e" if sixty._is_full_attention(layer)
                     else "qwen27b_gdn_e2e")
            tail.append(Node(mixer, layer))
            tail.append(Node("qwen27b_mlp_gdn_e2e", layer))
        return [Repeat(sixty._GROUP, count=groups - 1, stride=4, base=0), *tail]
    flat = []
    for layer in range(depth):
        mixer = ("qwen27b_fa_e2e" if sixty._is_full_attention(layer)
                 else "qwen27b_gdn_e2e")
        flat.append(Node(mixer, layer))
        flat.append(Node("qwen27b_mlp_gdn_e2e", layer))
    return flat


def stats(got, want):
    got = np.asarray(got, dtype=np.float32).reshape(-1)
    want = np.asarray(want, dtype=np.float32).reshape(-1)
    err = np.abs(got - want)
    scale = float(np.max(np.abs(want))) or 1.0
    return dict(
        max_err=float(np.max(err)),
        rms_err=float(np.sqrt(np.mean(err.astype(np.float64) ** 2))),
        rel_max=float(np.max(err)) / scale,
        rel_rms=float(np.sqrt(np.mean(err.astype(np.float64) ** 2)) /
                      np.sqrt(np.mean(want.astype(np.float64) ** 2))),
        signal_max=scale,
        signal_rms=float(np.sqrt(np.mean(want.astype(np.float64) ** 2))),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="issue121_depth_probe")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--depths", default="1,2,4,8,16,32,64")
    ap.add_argument("--dtypes", default="f32,bf16",
                    help="ACTIVATION storage to sweep")
    ap.add_argument("--weights", default="f32", choices=("f32", "bf16"),
                    help="DenseWeight storage; bf16 halves weight memory and is "
                         "independent of the activation dtype")
    ap.add_argument("--oracle-weights", default="match", choices=("match", "f32"),
                    help="'match' rounds the oracle's weights to --weights and so "
                         "measures KERNEL fidelity; 'f32' keeps the oracle on the "
                         "unquantized weights and so measures the MODEL cost of "
                         "the weight dtype")
    args = ap.parse_args(argv)

    abi = Abi()
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]

    x0 = np.asarray(gdn._golden()["x"], dtype=np.float32).reshape(ROWS, HIDDEN)

    print(f"lib {abi.path}   gpus {gpus}   depths {depths}   "
          f"activations {dtypes}   weights {args.weights}   "
          f"oracle-weights {args.oracle_weights}")
    print(f"input |x0|max = {float(np.max(np.abs(x0))):.4g}\n")

    ref_weights = model_weights(
        args.weights if args.oracle_weights == "match" else "f32")

    def setup(session):
        """Stage all 64 layers, converting to BF16 storage when asked."""
        weights = sixty._all_weights(session.abi)
        if args.weights == "bf16":
            import torch
            weights = [type(w)(w.layer_idx, w.role,
                               torch.from_numpy(np.ascontiguousarray(
                                   np.asarray(w.data, dtype=np.float32))
                               ).to(torch.bfloat16).contiguous(),
                               w.shard_id, DTYPE_BF16)
                       for w in weights]
            session._probe_keepalive = weights  # keep the tensors alive over bind
        for logical_id in range(session.active_device_count):
            session.bind_weights_from_host(logical_id, weights)
        return True

    # A trivial Case shell so open_session_for() stages all 64 layers of weights.
    shell = Case(name="probe", blurb="issue121 depth probe",
                 nodes=nodes_for(4), rows=ROWS, cols=HIDDEN,
                 expert_hint=gdn.EXPERT, tol=1.0,
                 setup=setup, make_input=lambda c: x0.reshape(-1).tolist(),
                 expect=lambda c, s: s)

    rid = 0x7100_0000
    rc = 0
    for dtype_name in dtypes:
        dtype = DTYPE_F32 if dtype_name == "f32" else DTYPE_BF16
        session = open_session_for(shell, gpus, abi, True)
        if session is None:
            print("setup failed"); return 2
        try:
            print(f"=== dtype {dtype_name} ===")
            print(f"{'depth':>5} {'|x|max':>9} {'|x|rms':>9} | "
                  f"{'maxerr':>10} {'relmax':>9} {'relrms':>9} (vs f32) | "
                  f"{'maxerr':>10} {'relmax':>9} {'relrms':>9} (vs bf16sim)")
            for depth in depths:
                pipeline = Pipeline(nodes_for(depth), abi, dtype)
                session.set_program(pipeline.payload())

                submitted = x0.reshape(-1)
                if dtype == DTYPE_BF16:
                    bits = np.ascontiguousarray(submitted).view(np.uint32)
                    rounded = (bits + np.uint32(0x7FFF) +
                               ((bits >> np.uint32(16)) & np.uint32(1)))
                    payload = (rounded >> np.uint32(16)).astype(np.uint16)
                    oracle_in = (payload.astype(np.uint32) <<
                                 np.uint32(16)).view(np.float32)
                else:
                    payload = np.ascontiguousarray(submitted, dtype=np.float32)
                    oracle_in = submitted

                rid += 1
                t0 = time.monotonic()
                session.submit(rid, payload, ROWS, HIDDEN, gdn.EXPERT, dtype=dtype)
                got, r, c = session.fetch(rid, ROWS * HIDDEN)
                dt = time.monotonic() - t0
                got = np.asarray(got, dtype=np.float32)

                want_f32 = oracle(oracle_in, depth, ident, ref_weights)[-1]
                want_sim = oracle(oracle_in, depth, bf16, ref_weights)[-1]
                s32 = stats(got, want_f32)
                ssim = stats(got, want_sim)
                print(f"{depth:>5} {s32['signal_max']:>9.4g} "
                      f"{s32['signal_rms']:>9.4g} | "
                      f"{s32['max_err']:>10.3e} {s32['rel_max']:>9.3e} "
                      f"{s32['rel_rms']:>9.3e}          | "
                      f"{ssim['max_err']:>10.3e} {ssim['rel_max']:>9.3e} "
                      f"{ssim['rel_rms']:>9.3e}   ({dt:.1f}s)")
                sys.stdout.flush()
            print()
        finally:
            session.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
