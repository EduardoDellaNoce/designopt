"""Behavioral tests for line search and the Pareto wrapper.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose

from transparent_optimization import (
    GoldenSectionOptions,
    NonlinearConstraints,
    OptimizationProblem,
    ParetoSearchOptions,
    golden_section_search,
    optimization_pareto_search_wrapper,
)


class GoldenSectionBehaviorTests(unittest.TestCase):
    """Test the documented behavior of the golden-section line search."""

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
        """Bracketing, sectioning, and interpolation recover a quadratic minimum."""

        result = golden_section_search(
            lambda design: float((design[0] - 2.0) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            options=self._options(),
        )

        self.assertAlmostEqual(result.step_size, 2.0, delta=1e-2)
        self.assertLess((result.step_size - 2.0) ** 2, 1e-4)
        self.assertEqual(result.iterations[-1].search_type, "quadratic_interpolation")
        phases = {record.search_type for record in result.iterations}
        self.assertEqual(phases, {"bracketing", "sectioning", "quadratic_interpolation"})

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
        """Sub-unit-EPS objective scaling does not disable interpolation."""

        result = golden_section_search(
            lambda design: float(1e-20 * (design[0] - 2.0) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            options=self._options(),
        )

        self.assertAlmostEqual(result.step_size, 2.0, delta=1e-10)

    def test_objective_closure_forwards_native_python_options(self) -> None:
        """A closure supplies the objective options."""

        target = 1.5
        result = golden_section_search(
            lambda design: float((design[0] - target) ** 2),
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            options=self._options(),
        )

        self.assertAlmostEqual(result.step_size, target, delta=1e-2)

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

        bracket_steps = [
            record.step_size for record in result.iterations if record.search_type == "bracketing"
        ]
        assert_allclose(bracket_steps[:4], np.array([0.0, 0.5, 1.5, 4.0]))
        self.assertIsNone(result.iterations[-1].objective)

    def test_rejects_invalid_algorithm_controls(self) -> None:
        """Iteration, bracketing, and sectioning controls have explicit domains."""

        invalid = (
            lambda: GoldenSectionOptions(max_iterations=0),
            lambda: GoldenSectionOptions(max_iterations=True),
            lambda: GoldenSectionOptions(initial_step_relative_factor=0.0),
            lambda: GoldenSectionOptions(initial_step_relative_factor=1.1),
            lambda: GoldenSectionOptions(bracketing_update_factor=1.0),
            lambda: GoldenSectionOptions(sectioning_relative_tolerance=0.0),
            lambda: GoldenSectionOptions(tolerance=np.inf),
        )
        for constructor in invalid:
            with self.subTest(constructor=constructor), self.assertRaises((TypeError, ValueError)):
                constructor()


class ParetoWrapperBehaviorTests(unittest.TestCase):
    """Exercise feasible-start policy and typed phase output."""

    @staticmethod
    def _options(seed: int) -> ParetoSearchOptions:
        """Return a small deterministic native Pareto-search configuration."""

        return ParetoSearchOptions(
            max_iterations=0,
            population_size=4,
            generator=default_rng(seed),
        )

    @staticmethod
    def _objective(points: np.ndarray) -> np.ndarray:
        """Return two smooth objectives for a bounded scalar design."""

        return np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))

    def test_infeasible_initial_point_runs_and_retains_feasibility_phase(self) -> None:
        """The default policy replaces an infeasible point before Pareto search."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.1]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: 0.75 - points[:, [0]],
            ),
        )
        result = optimization_pareto_search_wrapper(
            problem,
            options=self._options(11),
            log_evaluations=True,
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertIsNotNone(result.constraint_violation_feasible)
        self.assertLessEqual(float(result.constraint_violation_feasible), 1e-8)
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.75 - 1e-6)
        self.assertIsNotNone(result.constraint_log)

    def test_disabled_feasibility_policy_preserves_all_initial_points(self) -> None:
        """The explicit false policy bypasses feasible-start recovery."""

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
        result = optimization_pareto_search_wrapper(
            problem,
            options=self._options(12),
            find_feasible_initial_point=False,
        )

        assert_allclose(result.initial_feasible_design, initial)
        self.assertIsNone(result.feasibility_result)
        self.assertIsNone(result.constraint_violation_feasible)

    def test_any_infeasible_initial_point_triggers_recovery(self) -> None:
        """Any infeasible point of a mixed initial population triggers feasibility recovery."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([[0.8], [0.1]]),
            np.array([0.0]),
            np.array([1.0]),
            constraints=NonlinearConstraints(
                inequality=lambda points: 0.75 - points[:, [0]],
            ),
        )
        result = optimization_pareto_search_wrapper(
            problem,
            options=self._options(13),
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertEqual(result.initial_feasible_design.shape, (1, 1))
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.75 - 1e-6)

    def test_linear_constraint_keywords_participate_in_recovery(self) -> None:
        """Convenience matrices augment the native problem without changing its API."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.2]),
            np.array([0.0]),
            np.array([1.0]),
        )
        result = optimization_pareto_search_wrapper(
            problem,
            options=self._options(14),
            inequality_matrix=np.array([[-1.0]]),
            inequality_rhs=np.array([-0.7]),
        )

        self.assertIsNotNone(result.feasibility_result)
        self.assertGreaterEqual(result.initial_feasible_design[0, 0], 0.7 - 1e-6)

    def test_wrapper_policy_options_are_boolean(self) -> None:
        """Python rejects truthy non-booleans instead of silently changing policy."""

        problem = OptimizationProblem.from_bounds(
            self._objective,
            np.array([0.5]),
            np.array([0.0]),
            np.array([1.0]),
        )
        with self.assertRaises(TypeError):
            optimization_pareto_search_wrapper(  # type: ignore[arg-type]
                problem,
                options=self._options(15),
                find_feasible_initial_point=1,
            )


if __name__ == "__main__":
    unittest.main()
