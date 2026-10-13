"""The acceptance reporter must distinguish byte identity from closeness."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "qwen35_verify", Path(__file__).resolve().parents[3]
    / "python/tapid/bench/qwen35/qwen35_122b_verify.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def test_signed_zero_is_not_bit_identical():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([1.0, -0.0])
    result = verify.repeat_verdict([a, b])
    assert not result["bitwise_stable"]
    assert result["first_divergent_flat_index"] == 1
    assert len(set(result["repeat_sha256"])) == 2


def test_identical_nan_cannot_be_accepted_as_finite():
    a = torch.tensor([float("nan")])
    result = verify.repeat_verdict([a, a])
    assert result["bitwise_stable"]
    assert not result["all_finite"]
    assert not verify.strict_error_metrics(a, a)["passed"]


def test_accuracy_is_elementwise_and_independent_of_repeatability():
    got = torch.tensor([1.0, 1.1])
    expected = torch.ones(2)
    assert verify.repeat_verdict([got, got])["bitwise_stable"]
    result = verify.strict_error_metrics(got, expected)
    assert not result["passed"]
    assert result["mismatched_elements"] == 1
    assert verify.strict_error_metrics(expected, expected)["passed"]
