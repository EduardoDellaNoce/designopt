# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Retain each multidisciplinary feasible (MDF) feedback attempt, including retries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.io import RunResultsValue

from ._archive_fields import (
    _count,
    _fields,
    _flag,
    _indices,
    _items,
    _matrix,
    _nonnegative,
    _text,
    _vector,
)


@dataclass(frozen=True, slots=True, eq=False)
class AnalysisAttempt(ImmutableArrayRecord):
    """One attempt to solve the feedback equations of an MDF batch.

    Attributes
    ----------
    number : int
        One-based batch number before thinning. A retry shares its primary number.
    stage : str
        "cold" starts from the supplied feedback. "warm" uses the last solution.
        "fallback" retries from the supplied feedback with the fallback settings.
    status : str
        "converged" means all rows passed. "analysis_failed" means some did not.
        "max_discipline_rows" and "local_solve_failed" mark interrupted analyses.
    designs : FloatArray
        Design rows of the batch.
    initial_feedback : FloatArray
        Starting vector in group order, then feedback column order.
    converged, scaled_error, sweeps : BoolArray, FloatArray, IntArray
        Convergence, worst scaled error and sweep count per row. Empty on interruption.
        Positive infinity means the error was unavailable.
    calls, rows : Mapping[str, int]
        Actual work per discipline in this attempt alone.
    elapsed_seconds : float
        Wall time of this attempt.
    """

    number: int
    stage: str
    status: str
    designs: FloatArray
    initial_feedback: FloatArray
    converged: BoolArray
    scaled_error: FloatArray
    sweeps: IntArray
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    elapsed_seconds: float


def encode_attempts(attempts: tuple[AnalysisAttempt, ...]) -> list[RunResultsValue]:
    """Pack discipline names as values so a name cannot conflict with a JSON tag."""
    return [
        {
            "number": attempt.number,
            "stage": attempt.stage,
            "status": attempt.status,
            "designs": attempt.designs.tolist(),
            "initial_feedback": attempt.initial_feedback.tolist(),
            "converged": attempt.converged.tolist(),
            "scaled_error": attempt.scaled_error.tolist(),
            "sweeps": attempt.sweeps.tolist(),
            "work": [
                {"name": name, "calls": count, "rows": attempt.rows[name]}
                for name, count in attempt.calls.items()
            ],
            "elapsed_seconds": attempt.elapsed_seconds,
        }
        for attempt in attempts
    ]


def decode_attempts(
    data: RunResultsValue, *, designs: int, feedback: int, disciplines: tuple[str, ...]
) -> tuple[AnalysisAttempt, ...]:
    """Restore attempts and check batch order, retry pairing, work and array shapes."""
    attempts: list[AnalysisAttempt] = []
    for item in _items(data):
        fields = _fields(item)
        number = _count(fields["number"])
        stage, status = _text(fields["stage"]), _text(fields["status"])
        n = len(_items(fields["designs"]))
        points = _matrix(fields["designs"], n, designs)
        seed = _vector(fields["initial_feedback"])
        if len(seed) != feedback or not np.isfinite(seed).all() or not np.isfinite(points).all():
            raise ValueError("Invalid designs or feedback in an analysis attempt.")
        if stage == "fallback":
            if (
                not attempts
                or attempts[-1].number != number
                or attempts[-1].status != "analysis_failed"
                or attempts[-1].stage == "fallback"
                or not np.array_equal(attempts[-1].designs, points)
            ):
                raise ValueError("Fallback requires a failed primary analysis of the same batch.")
        elif (
            stage not in ("cold", "warm")
            or (stage == "warm" and (n != 1 or not feedback or number == 1))
            or number <= (attempts[-1].number if attempts else 0)
        ):
            raise ValueError("Invalid primary analysis stage or batch number.")

        converged = np.asarray([_flag(v) for v in _items(fields["converged"])], dtype=bool)
        error, sweeps = _vector(fields["scaled_error"]), _indices(fields["sweeps"])
        if status in ("max_discipline_rows", "local_solve_failed"):
            n = 0
        elif status != ("converged" if np.all(converged) else "analysis_failed"):
            raise ValueError("Analysis status and convergence flags disagree.")
        if (
            not len(converged) == len(error) == len(sweeps) == n
            or np.any(~(error >= 0))
            or np.any(converged & ~np.isfinite(error))
        ):
            raise ValueError("Invalid per-row evidence in an analysis attempt.")
        work = [_fields(entry) for entry in _items(fields["work"])]
        names = tuple(_text(entry["name"]) for entry in work)
        if len(names) != len(disciplines) or set(names) != set(disciplines):
            raise ValueError("Analysis attempt work does not match the disciplines.")
        attempts.append(
            AnalysisAttempt(
                number,
                stage,
                status,
                points,
                seed,
                converged,
                error,
                sweeps,
                {name: _count(entry["calls"]) for name, entry in zip(names, work, strict=True)},
                {name: _count(entry["rows"]) for name, entry in zip(names, work, strict=True)},
                _nonnegative(fields["elapsed_seconds"]),
            )
        )
    return tuple(attempts)
