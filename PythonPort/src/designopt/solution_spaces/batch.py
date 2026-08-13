"""Dependency-light batch execution for solution-space studies.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class BatchCase:
    id: str
    reference_id: str
    options: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class BatchRun:
    case: BatchCase
    result: object


@dataclass(frozen=True, slots=True)
class BatchResult:
    runs: tuple[BatchRun, ...]


def _parse_value(value: str) -> object:
    text = value.strip()
    if text.casefold() in {"true", "false"}:
        return text.casefold() == "true"
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def read_batch_cases(filename: str | Path) -> tuple[BatchCase, ...]:
    """Read the canonical CSV batch format with exact ID column handling."""

    path = Path(filename)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "ID" not in rows[0] or "ReferenceID" not in rows[0]:
        raise ValueError("batch table must contain exact ID and ReferenceID columns")
    return tuple(
        BatchCase(
            str(row["ID"]),
            str(row["ReferenceID"]),
            {
                key: _parse_value(value)
                for key, value in row.items()
                if key not in {"ID", "ReferenceID"} and value is not None
            },
        )
        for row in rows
    )


def run_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: Callable[[BatchCase], object] | None = None,
    seed: int | None = None,
) -> BatchResult:
    """Run cases with isolated evaluators and identical reproducible RNG starts."""

    fixed = {} if fixed_options is None else dict(fixed_options)
    runs: list[BatchRun] = []
    for case in cases:
        options = {**fixed, **case.options}
        evaluator = None if evaluator_factory is None else evaluator_factory(case)
        result = runner(evaluator=evaluator, rng=np.random.default_rng(seed), **options)
        runs.append(BatchRun(case, result))
    return BatchResult(tuple(runs))
