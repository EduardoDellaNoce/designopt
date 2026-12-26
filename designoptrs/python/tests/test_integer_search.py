# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check nonlinear mixed-integer searches and spatial bounds through the Python interface."""

import unittest
from collections.abc import Generator

import numpy as np

from designoptrs import (
    ConstraintResiduals,
    Interval,
    PointBounds,
    nonlinear_branch_and_bound,
    outer_approximation,
    spatial_branch_and_bound,
)
from designoptrs.contracts import FloatArray, OuterApproximationIteration


class IntegerSearch(unittest.TestCase):
    """Keep global evidence distinct from the outcomes of nested continuous solves."""

    def test_derivative_requests_share_the_tree_budget(self) -> None:
        """A counted gradient probe must appear in both the callback log and the outer count."""
        calls: list[float] = []
        probes: list[float] = []

        def objective(x: FloatArray) -> float:
            calls.append(float(x[0]))
            return float((x[0] - 1) ** 2)

        def gradient(x: FloatArray) -> Generator[FloatArray, float, FloatArray]:
            value = yield x
            probes.append(value)
            return 2 * (x - 1)

        solved = nonlinear_branch_and_bound(
            objective,
            [1.0],
            PointBounds([0.0], [2.0]),
            integer_variables=[0],
            constraints=lambda x: ConstraintResiduals([x[0] ** 2 - 4.0]),
            gradient=gradient,
            jacobian=lambda x: (2 * x[None, :], np.empty((0, 1))),
            options={
                "assume_convex": True,
                "local_options": {"common": {"max_iterations": 5}},
            },
        )
        self.assertEqual(solved["status"], "optimal")
        self.assertEqual(solved["absolute_gap"], 0.0)
        self.assertTrue(probes)
        self.assertEqual(solved["counts"]["objective"], len(calls))
        self.assertIsInstance(solved["history"][0]["constraints"], ConstraintResiduals)
        self.assertTrue(solved["local_runs"][0]["result"]["details"])

    def test_master_evidence_reaches_progress_without_history(self) -> None:
        """The master can finish while the caller stops the outer search."""
        records: list[OuterApproximationIteration] = []

        def stop(step: OuterApproximationIteration) -> bool:
            records.append(step)
            return True

        result = outer_approximation(
            lambda x: float((x[0] - 1.25) ** 2),
            [0.0],
            PointBounds([0.0], [3.0]),
            integer_variables=[0],
            gradient=lambda x: 2 * (x - 1.25),
            options={
                "assume_convex": True,
                "master_options": {"cuts": "gomory", "history_limit": 0},
                "retain_history": False,
            },
            progress=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["success"])
        self.assertEqual(result["history"], [])
        self.assertEqual(records[0]["master"]["status"], "optimal")
        self.assertEqual(records[0]["master"]["history"], [])

    def test_spatial_enclosures_and_callback_errors(self) -> None:
        """A rigorous enclosure reaches the solver and an exception keeps its original type."""
        bounds = PointBounds([-1.0], [1.0])

        def enclose(box: tuple[Interval, ...]) -> list[list[list[Interval]]]:
            self.assertIsInstance(box[0], Interval)
            return [[[Interval(2, 2)]]]

        result = spatial_branch_and_bound(
            lambda x: float(x[0] ** 2),
            [0.0],
            bounds,
            gradient=lambda x: 2 * x,
            interval_hessians=enclose,
        )
        self.assertTrue(result["bound_rigorous"])
        self.assertEqual(result["status"], "optimal")
        self.assertIsInstance(result["history"][0]["bounds"], PointBounds)
        self.assertTrue(result["relaxation_runs"])

        def fail(box: tuple[Interval, ...]) -> list[list[list[Interval]]]:
            raise LookupError("enclosure unavailable")

        with self.assertRaisesRegex(LookupError, "enclosure unavailable"):
            spatial_branch_and_bound(
                lambda x: float(x[0] ** 2),
                [0.0],
                bounds,
                gradient=lambda x: 2 * x,
                interval_hessians=fail,
            )

    def test_nested_options_reject_unused_controls(self) -> None:
        """Unknown master settings and an unsupported local solver fail before evaluation."""
        bounds = PointBounds([0.0], [1.0])

        def unexpected(x: FloatArray) -> float:
            self.fail("unexpected objective call")

        with self.assertRaisesRegex(ValueError, "local_solver"):
            nonlinear_branch_and_bound(
                unexpected,
                [0.0],
                bounds,
                integer_variables=[0],
                options={"local_solver": "multistart"},  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "cut_number"):
            outer_approximation(
                unexpected,
                [0.0],
                bounds,
                integer_variables=[0],
                options={"master_options": {"cut_number": 1}},  # type: ignore[arg-type]
            )
