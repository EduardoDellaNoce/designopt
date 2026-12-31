# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Accelerate a coupled feedback iteration in scaled response coordinates.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Let r = y - F(y) in scaled coordinates. Newton solves J p = -r for the
step p. Broyden starts from the identity. Its rank-one update enforces
the latest secant equation J Δy = Δr with minimum change to J.

Anderson acceleration fits the residual with recent differences Δr. It
subtracts the same combination of relaxed image differences from the
relaxed response. Adaptive Aitken relaxation instead changes a single
weight to minimize the extrapolated residual norm along the last update.

The methods assume locally regular equations. A singular solve or an
unrepresentable correction falls back to one relaxed fixed-point step.
Only the residual check at the new candidate can certify agreement.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray

from .problem import Discipline, Problem, local_jacobian


@dataclass
class _Iteration:
    """Keep the iteration state of one design row in one feedback group."""

    weight: float
    previous: FloatArray | None = None
    residual: FloatArray | None = None
    matrix: FloatArray | None = None
    steps: list[FloatArray] = field(default_factory=list)
    changes: list[FloatArray] = field(default_factory=list)

    def aitken(self, residual: FloatArray) -> float:
        """Estimate the next weight using a vector secant along the previous step."""
        if self.residual is not None:
            change = residual - self.residual
            norm2 = change @ change
            if norm2 > 0 and np.isfinite(norm2):
                estimate = -self.weight * (self.residual @ change) / norm2
                if np.isfinite(estimate):
                    self.weight = float(np.clip(estimate, 1e-4, 1.0))
        self.residual = residual.copy()
        return self.weight

    def direction(
        self, y: FloatArray, scales: FloatArray, residual: FloatArray, *, depth: int
    ) -> FloatArray | None:
        """Use Anderson mixing for positive depth, or Broyden's Jacobian otherwise."""
        if self.previous is not None and self.residual is not None:
            step = (y - self.previous) / scales
            change = residual - self.residual
            if depth:
                self.steps.append(step)
                self.changes.append(change)
                if len(self.steps) > depth:
                    self.steps.pop(0)
                    self.changes.pop(0)
            elif self.matrix is not None:
                norm2 = step @ step
                if norm2 > 0 and np.isfinite(norm2):
                    self.matrix += np.outer(change - self.matrix @ step, step) / norm2
        self.previous = y.copy()
        self.residual = residual.copy()

        if depth:
            if not self.changes:
                return None
            differences = np.column_stack(self.changes)
            coefficients = np.linalg.lstsq(differences, residual, rcond=None)[0]
            images = np.column_stack(self.steps) - self.weight * differences
            return -self.weight * residual - images @ coefficients

        if self.matrix is None:
            self.matrix = np.eye(len(y))
            return None
        return -self.weight * np.linalg.solve(self.matrix, residual)


def _jacobians(
    problem: Problem,
    disciplines: tuple[Discipline, ...],
    feedback: tuple[int, ...],
    scales: FloatArray,
    values: FloatArray,
    active: IntArray,
    charge: Callable[[Discipline, int], None],
) -> FloatArray:
    """Assemble scaled I - F_y from local response derivatives on unresolved rows."""
    size = len(feedback)
    matrices = np.tile(np.eye(size), (len(active), 1, 1))
    index = {col: j for j, col in enumerate(feedback)}
    for d in disciplines:
        inputs, outputs = problem.input_columns(d), problem.output_columns(d)
        for k, row in enumerate(active):
            charge(d, 1)
            block = local_jacobian(d, values[row : row + 1, inputs])
            for i, out in enumerate(outputs):
                if out not in index:
                    continue
                for j, source in enumerate(inputs):
                    if source in index:
                        a, b = index[out], index[source]
                        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                            matrices[k, a, b] -= block[i, j] * (scales[b] / scales[a])
    return matrices
