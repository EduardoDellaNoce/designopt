# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve one discipline's internal equations for fixed inputs.

The Powell hybrid method seeks a root of a square system for the local states
and outputs. Each row starts from the same declared values. A successful local
solve requires a small scaled residual. The initial values can select a branch
when several roots exist. The full-state formulations expose the same equations
directly to the optimizer and do not need a local solver.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    FloatArray,
    as_float_array,
    as_output_group,
    as_vector,
    read_only_array,
)
from designoptpy.point import Bounds
from designoptpy.point.equations import EquationProblem, EquationResult
from designoptpy.point.methods.powell_hybrid import PowellHybridOptions, powell_hybrid


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LocalSolveOptions:
    """Choose initial outputs and stopping controls for a residual-only discipline.

    Parameters
    ----------
    initial_outputs : array_like
        Finite vector in the discipline's output order, or a scalar for one output.
    tolerance : float, default=1e-10
        Nonnegative upper limit on the largest absolute scaled equation residual.
    max_iterations : int, default=100
        Limit on Powell hybrid iterations per row.

    Raises
    ------
    TypeError, ValueError
        A starting value or solver control is invalid.
    """

    initial_outputs: FloatArray
    options: PowellHybridOptions

    def __init__(
        self, initial_outputs: ArrayLike, *, tolerance: float = 1e-10, max_iterations: int = 100
    ) -> None:
        """Check the starting values and solver controls."""
        initial = as_vector(
            np.atleast_1d(as_float_array(initial_outputs, name="initial_outputs")),
            name="initial_outputs",
        )
        object.__setattr__(self, "initial_outputs", read_only_array(initial))
        options = PowellHybridOptions(
            residual_tolerance=tolerance,
            # A small gradient can stop a solvable perturbed row before the root test.
            gradient_tolerance=0.0,
            max_iterations=max_iterations,
            history_limit=1,
            retain_derivatives=False,
        )
        object.__setattr__(self, "options", options)


class LocalSolveError(RuntimeError):
    """Report a failed local solve with its discipline name, batch row and Point result."""

    def __init__(self, name: str, row: int, result: EquationResult) -> None:
        super().__init__(f"{name} failed at row {row}: {result.message}")
        self.name = name
        self.row = row
        self.result = result


def _residuals(
    function: Callable[[FloatArray], ArrayLike], inputs: FloatArray, name: str, scales: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Check that the discipline returned one finite equation per local unknown."""
    raw = as_output_group(function(inputs), len(inputs), name=f"{name} residual", finite=True)
    if raw.shape[1] != len(scales):
        raise ValueError(f"{name} returned {raw.shape[1]} equations, expected {len(scales)}.")
    with np.errstate(over="ignore", under="ignore"):
        scaled = raw / scales
    if not np.isfinite(scaled).all():
        raise ValueError(f"{name} scaled residual exceeds the floating-point range.")
    tiny = (scaled == 0) & (raw != 0)
    scaled[tiny] = np.copysign(np.finfo(float).smallest_subnormal, raw[tiny])
    return raw, scaled


@dataclass(frozen=True, slots=True, eq=False)
class _LocalEquations:
    """Expose the solved outputs through the ordinary discipline call contract."""

    name: str
    equations: Callable[[FloatArray], ArrayLike]
    initial: FloatArray
    bounds: Bounds
    scales: FloatArray
    output_width: int
    controls: LocalSolveOptions | None

    def __call__(
        self,
        inputs: FloatArray,
        *,
        reserve: Callable[[int], None] | None = None,
        local_error: FloatArray | None = None,
    ) -> FloatArray:
        """Charge residual batches and accumulate each row's largest final scaled error."""
        if self.controls is None:
            raise ValueError(f"{self.name} needs local_solve to compute outputs.")
        outputs = np.empty((len(inputs), self.output_width))

        def solve_row(row: FloatArray) -> EquationResult:
            def residual(points: FloatArray) -> FloatArray:
                if reserve is not None:
                    reserve(len(points))
                fixed = np.broadcast_to(row, (len(points), len(row)))
                packed = np.column_stack((fixed, points))
                return _residuals(self.equations, packed, self.name, self.scales)[1]

            model = EquationProblem(residual, self.initial, bounds=self.bounds)
            return powell_hybrid(model, options=options)

        options = self.controls.options
        for i, row in enumerate(inputs):
            result = solve_row(row)
            if not result.success:
                raise LocalSolveError(self.name, i, result)
            if local_error is not None:
                error = np.inf if result.residual_norm is None else result.residual_norm
                local_error[i] = max(local_error[i], error)
            outputs[i] = result.point[-self.output_width :]
        return outputs
