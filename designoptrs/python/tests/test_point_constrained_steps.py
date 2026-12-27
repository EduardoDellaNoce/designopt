"""Check original-unit evidence from constrained solver calls."""

# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

from typing import cast
import unittest

import numpy as np

from designoptrs import (
    ConstrainedIteration, ConstraintResiduals, DesignBox,
    LinearProgram, QuadraticProgram, optimize_constrained, solve_linear_program, solve_quadratic_program,
)
from designoptrs.contracts import CobyqaDiagnostics, FloatArray, InteriorPointDiagnostics, ProgramIteration


class ConstrainedSteps(unittest.TestCase):
    """Keep derivative callbacks and interpolation evidence distinct."""

    def test_program_stop_does_not_require_retained_history(self) -> None:
        """A host can inspect and stop a live program step without storing any history."""
        observed: list[int] = []

        def stop(step: ProgramIteration) -> bool:
            """Request a stop on the first step of each solve."""
            observed.append(step["phase"])
            return True

        problem = QuadraticProgram([[1.0]], [-4.0], [-3.0], [1.0])
        for result in (
            solve_quadratic_program(problem, [0.0], method="admm",
                                    options={"retain_history": False}, progress=stop),
            solve_quadratic_program(problem, [0.0], method="interior-point",
                                    options={"retain_history": False}, progress=stop),
            solve_linear_program(LinearProgram([-1.0], [0.0], [1.0]), method="interior-point",
                                 options={"retain_history": False}, progress=stop),
        ):
            self.assertEqual(result["status"], "stopped")
            self.assertFalse(result["success"])
            self.assertEqual(result["history"], [])
        self.assertEqual(observed, [5, 4, 4])

    def test_barrier_hessian_receives_current_multipliers(self) -> None:
        """A nonlinear inequality contributes its curvature to the Lagrangian."""
        seen: list[float] = []
        steps: list[ConstrainedIteration] = []

        def hessian(x: FloatArray, inequality: FloatArray, equality: FloatArray) -> FloatArray:
            """Evaluate the exact Lagrangian Hessian of the one-dimensional problem."""
            self.assertEqual((x.size, inequality.size, equality.size), (1, 1, 0))
            seen.append(float(inequality[0]))
            return np.array([[2.0 + 2.0 * inequality[0]]])

        def observe(record: ConstrainedIteration) -> bool:
            """Inspect the first step before returning control to the solver."""
            steps.append(record)
            return False

        result = optimize_constrained(
            "interior-point",
            lambda x: float((x[0] - 2.0) ** 2),
            lambda x: ConstraintResiduals([x[0] ** 2 - 1.0]),
            [0.5], DesignBox([-3.0], [3.0]),
            callbacks={"lagrangian_hessian": hessian},
            options={"hessian": "exact", "retain_evaluations": True},
            progress=observe,
        )
        self.assertTrue(result["success"])
        self.assertTrue(seen)
        self.assertIsNotNone(result["barrier_kkt"])
        diagnostics = steps[0]["diagnostics"]
        assert diagnostics is not None and "inertia_corrections" in diagnostics
        self.assertIsNotNone(cast(InteriorPointDiagnostics, diagnostics)["evaluation"])
        np.testing.assert_allclose(result["point"], [1.0], atol=1e-6)

    def test_quadratic_interpolation_preserves_model_axes(self) -> None:
        """A retained model has one Hessian per scalar output, with two axes for the variables."""
        result = optimize_constrained(
            "cobyqa",
            lambda x: float(x[1]),
            lambda x: ConstraintResiduals([x[0] ** 2 - x[1]]),
            [0.0, 0.0], DesignBox([-3.0, -3.0], [3.0, 3.0]),
            options={"max_iterations": 1, "retain_model": True, "retain_history": True},
        )
        model = result["history"][0]["diagnostics"]
        assert model is not None and "model_hessians" in model
        hessians = cast(CobyqaDiagnostics, model)["model_hessians"]
        assert hessians is not None
        self.assertEqual(hessians.shape, (2, 2, 2))
        np.testing.assert_allclose(hessians[1], [[2.0, 0.0], [0.0, 0.0]], atol=1e-10)
