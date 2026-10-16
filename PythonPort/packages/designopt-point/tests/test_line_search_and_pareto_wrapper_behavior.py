"""Check golden-section line searches and Pareto-search feasibility policies.

Controlled quadratics provide known line minima and curvature at different objective scales.
Pareto policy tests distinguish feasible-start recovery from preservation of the supplied
population.
Linear constraints and option values must reach the same problem used by the Python search.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose

from designopt.point import (
    FeasibleStartOptions,
    GoldenSectionOptions,
    LinearConstraints,
    MultiobjectiveOptimizationResult,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    golden_section_search,
    solve,
)


class GoldenSectionBehaviorTests(unittest.TestCase):
    """Check golden-section behavior against bounded quadratic line minima."""

    @staticmethod
    def _options(**changes: object) -> GoldenSectionOptions:
        """Construct accurate options while allowing one-test overrides."""

        values: dict[str, object] = {
            "initial_step_relative_factor": 0.1,
            "sectioning_relative_tolerance": 1e-4,
            "max_iterations": 40,
        }
        values.update(changes)
        return GoldenSectionOptions(**values)  # type: ignore[arg-type]

    def test_finds_quadratic_minimum_and_retains_all_phases(self) -> None:
        """Captured quadratic targets retain their analytic minima and admissible trace."""

        def captured_quadratic(target: float) -> Callable[[np.ndarray], float]:
            """Bind a target in a callable that the Python search evaluates."""

            def objective(design: np.ndarray) -> float:
                """Evaluate the quadratic with the captured target."""
                return float((design[0] - target) ** 2)

            return objective

        for target in (2.0, 1.5):
            with self.subTest(target=target):
                objective = captured_quadratic(target)
                result = golden_section_search(
                    objective, np.array([0.0]), np.array([1.0]), 4.0, options=self._options()
                )
                self.assertAlmostEqual(result.step_size, target, delta=1e-2)
                self.assertLess(objective(np.array([result.step_size])), 1e-4)
                self.assertTrue(result.iterations)
                self.assertTrue(all(0.0 <= item.step_size <= 4.0 for item in result.iterations))

    def test_respects_maximum_step(self) -> None:
        """A minimizer beyond the admissible line returns the maximum step."""

        result = golden_section_search(
            lambda design: float((design[0] - 10.0) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            3.0,
            options=self._options(),
        )

        self.assertGreaterEqual(result.step_size, 0.0)
        self.assertLessEqual(result.step_size, 3.0)
        self.assertAlmostEqual(result.step_size, 3.0, delta=1e-2)

    def test_retains_scaled_quadratic_curvature(self) -> None:
        """Objective scaling below machine epsilon does not disable quadratic interpolation."""

        result = golden_section_search(
            lambda design: float(1e-20 * (design[0] - 2.0) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            options=self._options(),
        )

        self.assertAlmostEqual(result.step_size, 2.0, delta=1e-10)

    def test_bracketing_controls_expansion_and_final_evaluation(self) -> None:
        """New controls affect trial steps and preserve unavailable final values."""

        result = golden_section_search(
            lambda design: float((design[0] - 1.5) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            options=self._options(
                initial_step_relative_factor=0.125,
                bracketing_update_factor=3.0,
                evaluate_final_step=False,
            ),
        )

        self.assertAlmostEqual(result.step_size, 1.5, delta=1e-2)
        self.assertIsNone(result.iterations[-1].objective)
        bracketing_steps = [
            item.step_size
            for item in result.iterations
            if item.search_type.casefold() == "bracketing"
        ]
        self.assertTrue(bracketing_steps)
        self.assertTrue(all(0.0 <= value <= 4.0 for value in bracketing_steps))
        self.assertTrue(all(np.diff(bracketing_steps) >= 0.0))

    def test_rejects_invalid_algorithm_controls(self) -> None:
        """Iteration, bracketing, and sectioning controls have explicit domains."""

        invalid = (
            lambda: GoldenSectionOptions(max_iterations=0),
            lambda: GoldenSectionOptions(max_iterations=True),
            lambda: GoldenSectionOptions(initial_step_relative_factor=0.0),
            lambda: GoldenSectionOptions(initial_step_relative_factor=1.1),
            lambda: GoldenSectionOptions(bracketing_update_factor=1.0),
            lambda: GoldenSectionOptions(sectioning_relative_tolerance=0.0),
            lambda: GoldenSectionOptions(sectioning_relative_tolerance=np.inf),
            lambda: GoldenSectionOptions(tolerance=0.1),  # type: ignore[call-arg]
        )
        for constructor in invalid:
            with self.subTest(constructor=constructor), self.assertRaises((TypeError, ValueError)):
                constructor()


class ParetoPolicyBehaviorTests(unittest.TestCase):
    """Exercise feasible-start policy and typed phase output."""

    @staticmethod
    def _options(seed: int) -> ParetoSearchOptions:
        """Return a small repeatable Python Pareto-search configuration."""

        return ParetoSearchOptions(
            max_iterations=0,
            population_size=4,
            generator=default_rng(seed),
        )

    @staticmethod
    def _objective(points: np.ndarray) -> np.ndarray:
        """Return two smooth objectives for a bounded scalar design."""

        return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))

    @staticmethod
    def _solve(
        problem: OptimizationProblem, **policies: object
    ) -> MultiobjectiveOptimizationResult:
        """Run seeded Pareto search through solve with the requested workflow options."""

        result = solve(problem, "pareto-search", **policies)  # type: ignore[arg-type]
        assert isinstance(result, MultiobjectiveOptimizationResult)
        return result

    def test_infeasible_initial_point_runs_and_retains_feasibility_phase(self) -> None:
        """Feasible-start recovery replaces an infeasible point before Pareto search."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.1]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: 0.75 - points[:, [0]],
            ),
        )
        result = self._solve(
            problem,
            options=self._options(11),
            log_evaluations=True,
            feasible_start=FeasibleStartOptions(),
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertIsNotNone(result.constraint_violation_feasible)
        self.assertLessEqual(float(result.constraint_violation_feasible), 1e-8)
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.75 - 1e-6)
        self.assertIsNotNone(result.constraint_log)

    def test_disabled_feasibility_policy_preserves_all_initial_points(self) -> None:
        """Without feasible_start, Pareto search keeps every supplied initial point."""

        initial = np.array([[0.1], [0.8]])
        problem = OptimizationProblem.from_bounds(
            self._objective,
            initial,
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: 0.75 - points[:, [0]],
            ),
        )
        result = self._solve(problem, options=self._options(12))

        assert_allclose(result.initial_feasible_design, initial)
        self.assertIsNone(result.feasibility_result)
        self.assertIsNone(result.constraint_violation_feasible)

    def test_any_infeasible_initial_point_triggers_recovery(self) -> None:
        """Every initial population row must satisfy the configured feasibility policy."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([[0.8], [0.1]]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: 0.75 - points[:, [0]],
            ),
        )
        result = self._solve(
            problem, options=self._options(13), feasible_start=FeasibleStartOptions()
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertEqual(result.initial_feasible_design.shape, (1, 1))
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.75 - 1e-6)

    def test_linear_constraints_participate_in_recovery(self) -> None:
        """Recovery moves the start into the linear inequality -x <= -0.7."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.2]),
            np.array([0.0]),
            np.array([1.0]),
            linear_constraints=LinearConstraints(1, [[-1.0]], [-0.7]),
        )
        result = self._solve(
            problem, options=self._options(14), feasible_start=FeasibleStartOptions()
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.7 - 1e-6)

    def test_policy_options_are_boolean(self) -> None:
        """Reject non-boolean policy values, including values that evaluate as true."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
        )
        with self.assertRaisesRegex(TypeError, "log_evaluations"):
            self._solve(problem, options=self._options(15), log_evaluations=1)
        with self.assertRaisesRegex(TypeError, "feasible_start"):
            self._solve(problem, options=self._options(15), feasible_start=True)

    def test_scalar_only_policies_reject_a_pareto_solver(self) -> None:
        """A Pareto archive has no single design to select or to refine."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
        )
        with self.assertRaisesRegex(ValueError, "return_best_feasible"):
            self._solve(problem, options=self._options(16), return_best_feasible=True)
        with self.assertRaisesRegex(ValueError, "refinement"):
            self._solve(problem, options=self._options(16), refinement="scipy-minimize")


if __name__ == "__main__":
    unittest.main()
