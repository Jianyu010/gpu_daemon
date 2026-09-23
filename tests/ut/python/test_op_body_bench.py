from __future__ import annotations

import pytest

from scripts.benchmark.op_body_report import parse_report


CSV_HEADER = (
    "csv,label,operation,round,rows_per_job,columns_per_job,jobs_per_stage,"
    "active_ctas,peak_concurrent_ctas,occupancy_ctas,median_us_per_job,stage_ms,"
    "wall_ms,aggregate_cta_seconds,failures"
)


def csv_row(
    *,
    label: str = "candidate",
    operation: str = "gate_up",
    round_: int = 0,
    rows_per_job: int = 4,
    columns_per_job: int = 256,
    jobs_per_stage: int = 64,
    active_ctas: int = 32,
    peak_concurrent_ctas: int = 32,
    occupancy_ctas: int = 264,
    median_us_per_job: float = 12.5,
    stage_ms: float = 0.8,
    wall_ms: float = 0.4,
    aggregate_cta_seconds: float = 0.0008,
    failures: int = 0,
) -> str:
    return (
        f"csv,{label},{operation},{round_},{rows_per_job},{columns_per_job},"
        f"{jobs_per_stage},{active_ctas},{peak_concurrent_ctas},{occupancy_ctas},"
        f"{median_us_per_job},{stage_ms},{wall_ms},{aggregate_cta_seconds},"
        f"{failures}"
    )


def test_parse_valid_csv_row_with_explicit_schema() -> None:
    report = parse_report([CSV_HEADER, csv_row()])

    assert report["samples"] == [
        {
            "label": "candidate",
            "operation": "gate_up",
            "round": 0,
            "rows_per_job": 4,
            "columns_per_job": 256,
            "jobs_per_stage": 64,
            "active_ctas": 32,
            "peak_concurrent_ctas": 32,
            "occupancy_ctas": 264,
            "median_us_per_job": 12.5,
            "stage_ms": 0.8,
            "wall_ms": 0.4,
            "aggregate_cta_seconds": 0.0008,
            "failures": 0,
        }
    ]


def test_parse_metadata_records_and_ignore_unrelated_output() -> None:
    report = parse_report(
        [
            "diagnostic text from the benchmark",
            "meta,benchmark_version,1",
            "meta,registered_shared_memory_bytes,40960",
            "meta,worker_cta_geometry,16x16",
            "meta,requested_ctas,80",
            "meta,warmup_ms,300",
            "meta,window_ms,1200",
            "meta,rounds,3",
            "meta,rng_seed,20260914",
            CSV_HEADER,
            csv_row(),
            "--- summary candidate (median over rounds) ---",
        ]
    )

    assert report["metadata"] == {
        "benchmark_version": "1",
        "registered_shared_memory_bytes": "40960",
        "worker_cta_geometry": "16x16",
        "requested_ctas": "80",
        "warmup_ms": "300",
        "window_ms": "1200",
        "rounds": "3",
        "rng_seed": "20260914",
    }


def test_reject_nonzero_failures() -> None:
    with pytest.raises(ValueError, match="failures must be zero"):
        parse_report([CSV_HEADER, csv_row(failures=1)])


def test_reject_missing_csv_columns() -> None:
    missing_active_ctas = CSV_HEADER.replace(",active_ctas", "")

    with pytest.raises(ValueError, match="CSV schema"):
        parse_report([missing_active_ctas, csv_row()])


def test_reject_sample_with_missing_value() -> None:
    missing_failures = csv_row().rsplit(",", maxsplit=1)[0]

    with pytest.raises(ValueError, match="CSV row has 13 values; expected 14"):
        parse_report([CSV_HEADER, missing_failures])


def test_non_gemm_operation_names_share_the_csv_contract() -> None:
    for operation in (
        "rmsnorm",
        "gdn_conv_silu",
        "gdn_scan_prep",
        "gdn_scan",
        "gdn_gate_norm",
        "qk_norm_rope",
        "full_attn_prefill",
    ):
        report = parse_report([CSV_HEADER, csv_row(operation=operation)])

        assert report["samples"][0]["operation"] == operation
        assert report["aggregates"][0]["operation"] == operation


def test_aggregate_medians_by_operation_and_shape() -> None:
    report = parse_report(
        [
            CSV_HEADER,
            csv_row(
                round_=0,
                median_us_per_job=10.0,
                stage_ms=0.64,
                wall_ms=0.32,
                aggregate_cta_seconds=0.00064,
            ),
            csv_row(
                round_=1,
                median_us_per_job=30.0,
                stage_ms=1.92,
                wall_ms=0.96,
                aggregate_cta_seconds=0.00192,
            ),
            csv_row(
                round_=2,
                median_us_per_job=20.0,
                stage_ms=1.28,
                wall_ms=0.64,
                aggregate_cta_seconds=0.00128,
            ),
            csv_row(
                operation="down_accum",
                rows_per_job=32,
                columns_per_job=128,
                jobs_per_stage=48,
                active_ctas=48,
                median_us_per_job=40.0,
                stage_ms=1.92,
                wall_ms=0.04,
                aggregate_cta_seconds=0.00192,
            ),
        ]
    )

    assert report["aggregates"] == [
        {
            "label": "candidate",
            "operation": "down_accum",
            "rows_per_job": 32,
            "columns_per_job": 128,
            "jobs_per_stage": 48,
            "active_ctas": 48,
            "peak_concurrent_ctas": 32,
            "occupancy_ctas": 264,
            "rounds": 1,
            "median_us_per_job": 40.0,
            "stage_ms": 1.92,
            "wall_ms": 0.04,
            "aggregate_cta_seconds": 0.00192,
            "failures": 0,
        },
        {
            "label": "candidate",
            "operation": "gate_up",
            "rows_per_job": 4,
            "columns_per_job": 256,
            "jobs_per_stage": 64,
            "active_ctas": 32,
            "peak_concurrent_ctas": 32,
            "occupancy_ctas": 264,
            "rounds": 3,
            "median_us_per_job": 20.0,
            "stage_ms": 1.28,
            "wall_ms": 0.64,
            "aggregate_cta_seconds": 0.00128,
            "failures": 0,
        },
    ]
