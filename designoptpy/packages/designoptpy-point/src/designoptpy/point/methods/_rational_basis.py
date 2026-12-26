# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Exact solves on a simplex basis in the original design coordinates.

The solver stores a slack column for each row, including equalities. A basic
slack absorbs its own row. Removing these columns and their rows leaves a
square system on the basic design coordinates. This system can be much smaller
than the tableau. Exact arithmetic treats each supplied binary number as data.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.point.program_models import LinearProgram
from designoptpy.point.results import SimplexBasis


def active_basis(program: LinearProgram, basis: SimplexBasis) -> tuple[IntArray, IntArray]:
    """Return row and design column indices of the reduced basis.

    Parameters
    ----------
    program : LinearProgram
        Continuous relaxation. Inequalities come before equalities.
    basis : SimplexBasis
        Basis of this relaxation.

    Returns
    -------
    rows, columns : IntArray
        Rows with nonbasic slacks and basic design columns, each of shape (k,).
    """
    n = program.bounds.dimension
    rows = np.flatnonzero(~np.isin(n + np.arange(basis.columns.size), basis.columns))
    return rows.astype(np.int64), basis.columns[basis.columns < n]


def solve_exact(matrix: FloatArray, rhs: Sequence[Fraction]) -> list[Fraction] | None:
    """Solve a small square linear system by exact Gaussian elimination.

    Parameters
    ----------
    matrix : FloatArray
        Finite matrix, shape (k, k).
    rhs : sequence of Fraction
        Right-hand side of length k.

    Returns
    -------
    list of Fraction or None
        Solution in column order, or None for a singular matrix.
    """
    rows = [
        [Fraction(float(value)) for value in row] + [target]
        for row, target in zip(matrix, rhs, strict=True)
    ]
    n = len(rows)
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for j in range(i + 1, n):
            if rows[j][i]:
                factor = rows[j][i] / rows[i][i]
                for k in range(i + 1, n + 1):
                    rows[j][k] -= factor * rows[i][k]

    solution = [Fraction()] * n
    for i in reversed(range(n)):
        residual = rows[i][-1]
        for j in range(i + 1, n):
            residual -= rows[i][j] * solution[j]
        solution[i] = residual / rows[i][i]
    return solution
