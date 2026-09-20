import torch

from tapid.phase5b.cases_dev.gdn_prefill_e2e import build_case, ref_gdn_prefill


def test_fixture_shapes_and_nontrivial_output():
    case = build_case()

    assert case["x"].shape == (257, 128)
    assert case["packed_weights"].shape == (131072,)
    assert case["dims"].tolist() == [257, 128, 2, 16, 6, 16]
    assert case["expected"].shape == (257, 128)
    assert torch.isfinite(case["expected"]).all()
    assert not torch.allclose(case["expected"], case["x"], atol=1e-6, rtol=0)
    assert case["expected"].abs().max().item() > 1e-3


def test_oracle_is_deterministic_and_weight_sensitive():
    first = build_case()
    second = build_case()

    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)

    changed = first["packed_weights"].clone()
    changed[128] += 0.01
    perturbed = ref_gdn_prefill(first["x"], changed)
    assert not torch.allclose(perturbed, first["expected"], atol=1e-6, rtol=0)
