"""Golden-vector format and reference-implementation tests."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tapid.phase5b.golden import randn, read_case, write_case  # noqa: E402
from tapid.phase5b.golden_cases import (  # noqa: E402
    CASES,
    HF_BACKED,
    TINY,
    generate,
    ref_causal_depthwise_conv_silu,
    ref_causal_gqa,
    ref_down_accum,
    ref_linear_kmajor,
    ref_partial_rope,
    ref_rms_norm,
)


# --- format -----------------------------------------------------------------


def test_case_round_trips_all_dtypes(tmp_path):
    path = str(tmp_path / "c.tapidgold")
    src = {
        "f": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "i32": torch.tensor([1, 2, 3], dtype=torch.int32),
        "i64": torch.tensor([4, 5], dtype=torch.int64),
        "scalar": torch.tensor(1e-6, dtype=torch.float32),
    }
    write_case(path, src)
    got = read_case(path)
    assert set(got) == set(src)
    for k in src:
        assert torch.equal(got[k], src[k]), k
        assert got[k].dtype == src[k].dtype


def test_bad_magic_is_rejected(tmp_path):
    path = str(tmp_path / "bad.tapidgold")
    with open(path, "wb") as fh:
        fh.write(b"XXXX" + b"\0" * 8)
    with pytest.raises(ValueError, match="not a .tapidgold"):
        read_case(path)


def test_generation_is_deterministic(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    generate(a, tier="tiny", names=["rmsnorm", "down_accum"])
    generate(b, tier="tiny", names=["rmsnorm", "down_accum"])
    for name in ("rmsnorm", "down_accum"):
        pa = f"{a}/tiny/{name}.tapidgold"
        pb = f"{b}/tiny/{name}.tapidgold"
        with open(pa, "rb") as fa, open(pb, "rb") as fb:
            assert fa.read() == fb.read(), f"{name} is not byte-reproducible"


def test_all_analytic_cases_generate(tmp_path):
    written = generate(str(tmp_path), tier="tiny")
    assert len(written) == len(CASES) - len(HF_BACKED)
    for path in written:
        case = read_case(path)
        assert any(k.startswith("expected") for k in case), f"{path} has no expected tensor"


def test_gdn_scan_refuses_to_fabricate_a_reference():
    """The GDN recurrence must come from the pinned HF module, not a guess."""
    with pytest.raises(NotImplementedError, match="no analytic reference"):
        CASES["gdn_scan"](TINY)


# --- reference implementations ---------------------------------------------


def test_rms_norm_matches_manual_formula():
    x = randn((4, 8), seed=1)
    w = torch.ones(8)
    got = ref_rms_norm(x, w, 1e-6)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(got, want, atol=1e-6)


def test_kmajor_layout_matches_hf_linear():
    """The stored k-major weight must equal F.linear with the HF-layout one."""
    x = randn((5, 7), seed=2)
    w_hf = randn((11, 7), seed=3)          # [out, in], HF convention
    got = ref_linear_kmajor(x, w_hf.t().contiguous())
    want = torch.nn.functional.linear(x, w_hf)
    assert torch.allclose(got, want, atol=1e-5)


def test_down_accum_is_not_equal_to_plain_projection():
    """Guards the #1 silent-break risk: `=` where `+=` was required."""
    h = randn((4, 6), seed=4)
    w = randn((6, 3), seed=5)
    residual = randn((4, 3), seed=6)
    accum = ref_down_accum(h, w, residual)
    plain = ref_linear_kmajor(h, w)
    assert not torch.allclose(accum, plain, atol=1e-3)
    assert torch.allclose(accum - plain, residual, atol=1e-5)


def test_partial_rope_leaves_the_tail_untouched():
    """partial_rotary_factor=0.25: only the first quarter of the head rotates."""
    x = randn((3, 1, 16), seed=7)
    rotary_dim = 4
    cos = torch.cos(torch.zeros(3, 1, rotary_dim) + 0.3)
    sin = torch.sin(torch.zeros(3, 1, rotary_dim) + 0.3)
    got = ref_partial_rope(x, cos, sin, rotary_dim)
    assert torch.allclose(got[..., rotary_dim:], x[..., rotary_dim:], atol=1e-6)
    assert not torch.allclose(got[..., :rotary_dim], x[..., :rotary_dim], atol=1e-3)


def test_causal_attention_ignores_the_future():
    """Perturbing the last row must not change earlier outputs."""
    q = randn((6, 12), seed=8)
    k = randn((6, 4), seed=9)
    v = randn((6, 4), seed=10)
    base = ref_causal_gqa(q, k, v, n_q_heads=3, n_kv_heads=1)

    v2 = v.clone()
    v2[-1] += 100.0
    perturbed = ref_causal_gqa(q, k, v2, n_q_heads=3, n_kv_heads=1)

    assert torch.allclose(base[:-1], perturbed[:-1], atol=1e-5)
    assert not torch.allclose(base[-1], perturbed[-1], atol=1e-3)


def test_gqa_repeats_kv_heads_not_q_heads():
    """With 1 kv head, every q head must attend over the same k/v."""
    q = torch.cat([torch.ones(4, 3), torch.ones(4, 3)], dim=-1)
    k = randn((4, 3), seed=11)
    v = randn((4, 3), seed=12)
    out = ref_causal_gqa(q, k, v, n_q_heads=2, n_kv_heads=1)
    assert torch.allclose(out[:, :3], out[:, 3:], atol=1e-6)


def test_depthwise_conv_is_causal():
    """A width-4 causal conv: row t must not see row t+1."""
    x = torch.zeros(6, 2)
    x[3] = 1.0
    w = torch.ones(2, 4)
    out = ref_causal_depthwise_conv_silu(x, w, 4)
    # SiLU(0) == 0, so untouched positions stay zero.
    assert torch.allclose(out[:3], torch.zeros(3, 2), atol=1e-6)
    # The impulse influences t=3..6 (its own position plus width-1 after).
    assert (out[3:] .abs() > 1e-6).any()


def test_depthwise_conv_respects_the_tap_window():
    """An impulse must not influence beyond width-1 rows downstream."""
    x = torch.zeros(10, 1)
    x[2] = 1.0
    w = torch.ones(1, 4)
    out = ref_causal_depthwise_conv_silu(x, w, 4)
    assert torch.allclose(out[6:], torch.zeros(4, 1), atol=1e-6)
