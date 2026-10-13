import pytest

from scripts.benchmark import transformers_prefill_timing as timing


def test_summary_uses_conventional_median_for_even_repeat_count():
    summary = timing._summarize([1.0, 3.0])

    assert summary["count"] == 2
    assert summary["median_seconds"] == 2.0
    assert summary["median_ms"] == 2000.0


def test_summary_rejects_non_finite_samples():
    with pytest.raises(ValueError, match="finite"):
        timing._summarize([1.0, float("nan")])
