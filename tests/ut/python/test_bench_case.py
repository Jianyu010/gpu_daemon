from __future__ import annotations

import math

import pytest

from tapid.bench.case import Case, compare


def _case(cols: int) -> Case:
    return Case(
        name="numbers",
        blurb="comparison test",
        nodes=[],
        rows=1,
        cols=cols,
        tol=1e-2,
        make_input=lambda _case: [],
        expect=lambda _case, _submitted: [],
    )


def test_compare_rejects_nan_at_first_affected_index():
    result = compare(_case(2), [0.0, math.nan], [0.0, 0.0])

    assert not result.ok
    assert result.worst_index == 1
    assert math.isnan(result.got)
    assert result.want == 0.0
    assert "non-finite comparison" in result.detail


def test_compare_rejects_infinite_oracle_value():
    result = compare(_case(2), [0.0, 1.0], [0.0, math.inf])

    assert not result.ok
    assert result.worst_index == 1
    assert result.got == 1.0
    assert result.want == math.inf
    assert "non-finite comparison" in result.detail


def test_compare_rejects_non_finite_error_from_finite_operands():
    result = compare(_case(1), [1e308], [-1e308])

    assert not result.ok
    assert result.worst_index == 0
    assert result.max_err == math.inf
    assert "non-finite error" in result.detail


@pytest.mark.parametrize("got,want", [(1.0, 1.0), (1.001, 1.0)])
def test_compare_preserves_finite_comparisons(got, want):
    result = compare(_case(1), [got], [want])

    assert result.ok
    assert result.detail == ""
