# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check affine feasibility from the supplied coefficients before roundoff can hide a violation."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point.methods._gap import _round_up
from designoptpy.point.problem import LinearConstraints


def linear_residuals(
    source: LinearConstraints, point: FloatArray
) -> tuple[list[Fraction], list[Fraction]]:
    """Recompute linear rows from coefficients before cancellation can hide a violation."""
    coordinates = [Fraction(float(x)) for x in point]

    def evaluate(matrix: FloatArray, rhs: FloatArray) -> list[Fraction]:
        residuals: list[Fraction] = []
        for row, limit in zip(matrix, rhs, strict=True):
            residual = -Fraction(float(limit))
            for j in np.flatnonzero(row):
                residual += Fraction(float(row[j])) * coordinates[j]
            residuals.append(residual)
        return residuals

    return (
        evaluate(np.asarray(source.inequality_matrix), np.asarray(source.inequality_rhs)),
        evaluate(np.asarray(source.equality_matrix), np.asarray(source.equality_rhs)),
    )


def linear_violation(source: LinearConstraints, point: FloatArray) -> float:
    """Round the largest violation up for comparison with any finite tolerance."""
    inequality, equality = linear_residuals(source, point)
    excess = max([Fraction(0), *inequality, *map(abs, equality)])
    rounded = _round_up(excess)
    return math.inf if rounded is None else rounded
