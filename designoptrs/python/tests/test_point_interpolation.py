# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check interpolation evidence through the installed Python interface."""

from __future__ import annotations

import unittest

import numpy as np

import designoptrs as opt
from designoptrs.contracts import FloatArray


class InterpolationTests(unittest.TestCase):
    """Exercise progress, workflow dispatch and typed evidence."""

    def test_quadratic_samples_reach_progress_without_history(self) -> None:
        """A stop at the first fit keeps its dimensions even when the solver discards history."""
        for method in (opt.uobyqa, opt.newuoa, opt.bobyqa, opt.lincoa):
            with self.subTest(method=method.__name__):
                bounds = (
                    opt.PointBounds([-2.0], [2.0])
                    if method is opt.bobyqa
                    else opt.PointBounds.unbounded(1)
                )
                models: list[FloatArray] = []

                def stop(
                    row: opt.UobyqaIteration
                    | opt.NewuoaIteration
                    | opt.BobyqaIteration
                    | opt.LincoaIteration,
                ) -> bool:
                    hessian = row["model_hessian"]
                    assert hessian is not None
                    models.append(hessian)
                    return True

                result = method(
                    lambda rows: rows[:, 0] ** 2,
                    [1.0],
                    bounds,
                    vectorized=True,
                    options={"retain_model": True, "retain_history": False},
                    progress=stop,
                )
                self.assertEqual(result["status"], "stopped")
                self.assertEqual(result["history"], [])
                self.assertEqual(len(models), 1)
                np.testing.assert_allclose(models[0], [[2.0]], atol=1e-12)

    def test_cobyla_retains_residual_objects(self) -> None:
        """Typed residuals stay with their observed designs in the simplex and result."""
        result = opt.cobyla(
            lambda x: float(x[0] ** 2),
            [1.0],
            opt.PointBounds.unbounded(1),
            constraints=lambda x: opt.ConstraintResiduals([0.5 - x[0]]),
            options={"max_iterations": 1, "retain_simplex": True},
        )
        row = result["history"][0]
        assert row["simplex"] is not None
        self.assertEqual(np.shape(row["simplex"]), (2, 1))
        for point, residual in (
            (row["point"], row["constraints"]),
            (result["point"], result["final_constraints"]),
        ):
            assert residual is not None
            np.testing.assert_allclose(residual.inequality, [0.5 - point[0]])

    def test_linear_rows_survive_workflow_dispatch(self) -> None:
        """A feasible solution can need samples on the other side of a linear constraint."""
        samples: list[float] = []

        def cost(x: FloatArray) -> float:
            samples.append(float(x[0]))
            return float(x[0] ** 2)

        result = opt.solve(
            cost,
            [0.5],
            opt.PointBounds.unbounded(1),
            solver="lincoa",
            linear_constraints={"inequality_matrix": [[-1.0]], "inequality_rhs": [-0.5]},
            linear_tolerance=0.0,
            log_evaluations=True,
        )
        self.assertTrue(result["success"], result["message"])
        self.assertEqual(result["details"]["kind"], "lincoa")
        self.assertLess(min(samples), 0.5)
        self.assertEqual(result["counts"]["total"], len(samples))
        self.assertEqual(result["point"][0], 0.5)

    def test_invalid_constraint_sources_fail_before_sampling(self) -> None:
        """The workflow cannot infer linear coefficients from a callback."""
        def unexpected(x: FloatArray) -> float:
            raise AssertionError(f"unexpected objective at {x}")

        with self.assertRaisesRegex(ValueError, "linear constraints"):
            opt.solve(
                unexpected,
                [0.0],
                opt.PointBounds.unbounded(1),
                solver="lincoa",
                constraints=lambda x: opt.ConstraintResiduals([x[0]]),
            )
        with self.assertRaisesRegex(ValueError, "linear_tolerance"):
            opt.lincoa(unexpected, [0.0], opt.PointBounds.unbounded(1), linear_tolerance=0.1)

    def test_progress_exception_is_preserved(self) -> None:
        """A failed host observer must not appear as a normal stop."""
        def fail(row: opt.NewuoaIteration) -> bool:
            raise ArithmeticError(f"decision {row['iteration']}")

        with self.assertRaisesRegex(ArithmeticError, "decision 1"):
            opt.newuoa(
                lambda x: float(x[0] ** 2), [1.0], opt.PointBounds.unbounded(1), progress=fail
            )
