#!/usr/bin/env python3
"""Parse and summarize ``op_body_bench`` CSV records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO


CSV_FIELDS = (
    "label",
    "operation",
    "round",
    "rows_per_job",
    "columns_per_job",
    "jobs_per_stage",
    "active_ctas",
    "peak_concurrent_ctas",
    "occupancy_ctas",
    "median_us_per_job",
    "stage_ms",
    "wall_ms",
    "aggregate_cta_seconds",
    "failures",
)

INTEGER_FIELDS = {
    "round",
    "rows_per_job",
    "columns_per_job",
    "jobs_per_stage",
    "active_ctas",
    "peak_concurrent_ctas",
    "occupancy_ctas",
    "failures",
}
FLOAT_FIELDS = {
    "median_us_per_job",
    "stage_ms",
    "wall_ms",
    "aggregate_cta_seconds",
}
POSITIVE_INTEGER_FIELDS = {
    "rows_per_job",
    "columns_per_job",
    "jobs_per_stage",
    "active_ctas",
    "peak_concurrent_ctas",
    "occupancy_ctas",
}


def _parse_sample(values: list[str], line_number: int) -> dict[str, Any]:
    if len(values) != len(CSV_FIELDS):
        raise ValueError(
            f"line {line_number}: CSV row has {len(values)} values; "
            f"expected {len(CSV_FIELDS)}"
        )

    sample: dict[str, Any] = {}
    for field, value in zip(CSV_FIELDS, values):
        try:
            if field in INTEGER_FIELDS:
                sample[field] = int(value)
            elif field in FLOAT_FIELDS:
                sample[field] = float(value)
            else:
                if not value:
                    raise ValueError("must not be empty")
                sample[field] = value
        except ValueError as error:
            raise ValueError(
                f"line {line_number}: invalid {field} value {value!r}"
            ) from error

    for field in POSITIVE_INTEGER_FIELDS:
        if sample[field] <= 0:
            raise ValueError(f"line {line_number}: {field} must be positive")
    if sample["round"] < 0:
        raise ValueError(f"line {line_number}: round must be nonnegative")
    if sample["active_ctas"] > sample["jobs_per_stage"]:
        raise ValueError(
            f"line {line_number}: active_ctas must not exceed jobs_per_stage"
        )
    for field in FLOAT_FIELDS:
        if not math.isfinite(sample[field]) or sample[field] < 0.0:
            raise ValueError(
                f"line {line_number}: {field} must be finite and nonnegative"
            )
    if sample["failures"] != 0:
        raise ValueError(f"line {line_number}: failures must be zero")
    return sample


def _aggregate(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        key = (
            sample["label"],
            sample["operation"],
            sample["rows_per_job"],
            sample["columns_per_job"],
        )
        groups[key].append(sample)

    aggregates = []
    for key in sorted(groups):
        group = groups[key]
        jobs_per_stage = {sample["jobs_per_stage"] for sample in group}
        active_ctas = {sample["active_ctas"] for sample in group}
        peak_concurrent_ctas = {sample["peak_concurrent_ctas"] for sample in group}
        occupancy_ctas = {sample["occupancy_ctas"] for sample in group}
        if (
            len(jobs_per_stage) != 1
            or len(active_ctas) != 1
            or len(peak_concurrent_ctas) != 1
            or len(occupancy_ctas) != 1
        ):
            raise ValueError(
                "inconsistent jobs_per_stage, active_ctas, peak_concurrent_ctas, "
                "or occupancy_ctas for "
                f"label={key[0]!r}, operation={key[1]!r}, "
                f"shape={key[2]}x{key[3]}"
            )
        aggregates.append(
            {
                "label": key[0],
                "operation": key[1],
                "rows_per_job": key[2],
                "columns_per_job": key[3],
                "jobs_per_stage": jobs_per_stage.pop(),
                "active_ctas": active_ctas.pop(),
                "peak_concurrent_ctas": peak_concurrent_ctas.pop(),
                "occupancy_ctas": occupancy_ctas.pop(),
                "rounds": len(group),
                "median_us_per_job": statistics.median(
                    sample["median_us_per_job"] for sample in group
                ),
                "stage_ms": statistics.median(sample["stage_ms"] for sample in group),
                "wall_ms": statistics.median(sample["wall_ms"] for sample in group),
                "aggregate_cta_seconds": statistics.median(
                    sample["aggregate_cta_seconds"] for sample in group
                ),
                "failures": 0,
            }
        )
    return aggregates


def parse_report(lines: Iterable[str]) -> dict[str, Any]:
    """Parse benchmark records and return metadata, samples, and medians."""

    metadata: dict[str, str] = {}
    samples: list[dict[str, Any]] = []
    saw_header = False

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if not (line.startswith("csv,") or line.startswith("meta,")):
            continue
        record = next(csv.reader([line]))
        if record[0] == "meta":
            if len(record) != 3 or not record[1]:
                raise ValueError(
                    f"line {line_number}: metadata record must be meta,key,value"
                )
            key, value = record[1:]
            if key in metadata:
                raise ValueError(f"line {line_number}: duplicate metadata key {key!r}")
            metadata[key] = value
            continue

        values = record[1:]
        if values and values[0] == "label":
            if tuple(values) != CSV_FIELDS:
                raise ValueError(
                    f"line {line_number}: CSV schema must be {','.join(CSV_FIELDS)}"
                )
            saw_header = True
            continue
        if not saw_header:
            raise ValueError(f"line {line_number}: CSV sample precedes schema header")
        samples.append(_parse_sample(values, line_number))

    return {
        "metadata": metadata,
        "samples": samples,
        "aggregates": _aggregate(samples),
    }


def _open_input(path: str) -> TextIO:
    if path == "-":
        return sys.stdin
    return Path(path).open(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="benchmark output to parse, or - for stdin",
    )
    args = parser.parse_args(argv)
    input_stream = _open_input(args.input)
    try:
        report = parse_report(input_stream)
    finally:
        if input_stream is not sys.stdin:
            input_stream.close()
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
