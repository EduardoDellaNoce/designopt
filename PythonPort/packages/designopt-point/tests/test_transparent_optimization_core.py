"""Check point problem models and numerical optimization building blocks.

Literal residuals and objective terms provide known feasibility and scalar merit values.
Analytic quadratics provide derivative and secant-equation references.
Controlled Gaussian predictions provide expected improvement and improvement-probability values.
Line-search traces must associate each evaluated design with its recorded objective.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from designopt.point import (
    BacktrackingOptions,
    Bounds,
    ConstraintValues,
    EvaluationOptions,
    GaussianProcess,
    GaussianProcessPrediction,
    NonlinearConstraints,
    ObjectiveEvaluator,
    OptimizationProblem,
    ScalarizationOptions,
    backtracking_search,
    bfgs_hessian_update,
    bfgs_inverse_update,
    expected_improvement,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
    golden_section_search,
    logarithmic_barrier,
    objective_base_terms,
    probability_of_improvement,
    scalarize_linear,
)


class ProblemModelTests(unittest.TestCase):
    """Exercise bounds, constraints, evaluation, and common traces."""

    def test_bounds_clip_contains_and_maximum_step(self) -> None:
        """Bounds operate sample-wise and preserve fixed dimensions."""

        bounds = Bounds(lower=np.array([-1.0, 2.0]), upper=np.array([3.0, 2.0]))
        clipped = bounds.clip(np.array([[5.0, 0.0], [1.0, 2.0]]))
        assert_allclose(clipped, np.array([[3.0, 2.0], [1.0, 2.0]]))
        self.assertEqual(bounds.contains(clipped).tolist(), [True, True])
        step = bounds.maximum_step(np.array([1.0, 2.0]), np.array([2.0, 0.0]))
        assert_allclose(step, np.array([1.0]))

    def test_constraint_callbacks_are_normalized_sample_major(self) -> None:
        """Scalar and vector callbacks become explicit residual matrices."""

        constraints = NonlinearConstraints(
            inequality=lambda points: points[:, 0] - 1.0,
            equality=lambda points: np.column_stack((points[:, 1], points[:, 0] + points[:, 1])),
        )
        values = constraints.evaluate(np.array([[0.0, 0.0], [2.0, -2.0]]))
        self.assertEqual(values.inequality.shape, (2, 1))
        self.assertEqual(values.equality.shape, (2, 2))
        self.assertEqual(values.feasible().tolist(), [True, False])
        assert_allclose(values.violation(), np.array([0.0, 3.0]))

    def test_multiobjective_scalarization_and_penalty_record(self) -> None:
        """Evaluator retains raw objectives while exposing one merit value."""

        problem = OptimizationProblem.from_bounds(
            objective=lambda points: np.column_stack((points[:, 0], points[:, 0] ** 2)),
            initial_design=np.array([1.0]),
            lower=np.array([-2.0]),
            upper=np.array([2.0]),
            constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] - 0.5),
        )
        scalarization = ScalarizationOptions(weights=np.array([2.0, 3.0]))
        evaluator = ObjectiveEvaluator(
            problem,
            EvaluationOptions(
                scalarizer=lambda values: scalarize_linear(values, scalarization),
                penalty_constant=2.0,
            ),
        )
        merits, records = evaluator.evaluate(np.array([[0.0], [1.0]]))
        assert_allclose(merits, np.array([0.0, 5.125]))
        assert_allclose(records[1].base_objectives, np.array([1.0, 1.0]))
        self.assertAlmostEqual(records[1].inequality_penalty, 0.25)
        self.assertEqual(evaluator.objective_evaluations, 2)
        self.assertEqual(evaluator.constraint_evaluations, 2)

    def test_objective_meta_terms_derive_limit_normalization(self) -> None:
        """Only limit penalties are normalized using the available finite limit scale."""

        values = np.array([[2.0, 5.0], [4.0, 1.0]])
        options = ScalarizationOptions(
            weights=np.array([2.0, 1.0]),
            nominal=np.array([3.0, 2.0]),
            lower=np.array([1.0, 0.0]),
            upper=np.array([5.0, 4.0]),
        )
        raw, nominal, lower, upper = objective_base_terms(values, options)
        assert_allclose(raw, [[4.0, 5.0], [8.0, 1.0]])
        assert_allclose(nominal, [[2.0, 3.0], [2.0, 1.0]])
        assert_allclose(lower, np.zeros((2, 2)))
        assert_allclose(upper, [[0.0, 0.25], [0.0, 0.0]])
        assert_allclose(
            scalarize_linear(
                values,
                ScalarizationOptions(lower=np.array([1.0, 0.0]), upper=np.array([5.0, 4.0])),
            ),
            [0.25, 0.0],
        )

    def test_log_barrier_marks_boundary_and_infeasible_values(self) -> None:
        """The strict logarithmic barrier is infinite at and beyond zero."""

        result = logarithmic_barrier(np.array([[-2.0, -1.0, 0.0, 1.0]]))
        assert_allclose(result[0, :2], np.array([-np.log(2.0), 0.0]))
        self.assertTrue(np.all(np.isinf(result[0, 2:])))

    def test_constraint_values_validate_shared_sample_count(self) -> None:
        """Mismatched residual batches are rejected at the data boundary."""

        with self.assertRaises(ValueError):
            ConstraintValues(np.zeros((2, 1)), np.zeros((3, 1)))


class NumericalBuildingBlockTests(unittest.TestCase):
    """Verify finite differences, quasi-Newton updates, and line searches."""

    def test_finite_differences_recover_quadratic_derivatives(self) -> None:
        """Central differences recover analytic gradient, Jacobian, and Hessian."""

        point = np.array([0.7, -1.2])

        def scalar(x: np.ndarray) -> float:
            return float(x[0] ** 2 + 3.0 * x[1] ** 2 + x[0] * x[1])

        def vector(x: np.ndarray) -> np.ndarray:
            return np.array([x[0] * x[1], x[0] + 2.0 * x[1]])

        assert_allclose(
            finite_difference_gradient(scalar, point),
            np.array([2.0 * point[0] + point[1], 6.0 * point[1] + point[0]]),
            rtol=2e-5,
            atol=2e-5,
        )
        assert_allclose(
            finite_difference_jacobian(vector, point),
            np.array([[point[1], point[0]], [1.0, 2.0]]),
            rtol=2e-5,
            atol=2e-5,
        )
        assert_allclose(
            finite_difference_hessian(scalar, point),
            np.array([[2.0, 1.0], [1.0, 6.0]]),
            rtol=3e-3,
            atol=3e-3,
        )

    def test_bfgs_updates_satisfy_secant_equations(self) -> None:
        """Accepted Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates preserve the direct and inverse
        secant equations.

        The direct matrix maps displacement to gradient change. Its inverse maps gradient change
        back to displacement.
        """

        step = np.array([1.0, 0.0])
        gradient_change = np.array([2.0, 1.0])
        hessian, accepted_hessian = bfgs_hessian_update(np.eye(2), step, gradient_change)
        inverse, accepted_inverse = bfgs_inverse_update(np.eye(2), step, gradient_change)
        self.assertTrue(accepted_hessian)
        self.assertTrue(accepted_inverse)
        assert_allclose(hessian @ step, gradient_change)
        assert_allclose(inverse @ gradient_change, step)

    def test_line_searches_find_descent_step_and_record_work(self) -> None:
        """Golden-section and Armijo searches produce auditable evaluation traces."""

        def objective(point: np.ndarray) -> float:
            return float((point[0] - 2.0) ** 2)

        golden = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 4.0)
        backtracking = backtracking_search(
            objective,
            np.array([0.0]),
            np.array([1.0]),
            4.0,
            gradient=np.array([-4.0]),
            options=BacktrackingOptions(sufficient_decrease_fraction=0.3),
        )
        self.assertAlmostEqual(golden.step_size, 2.0, places=4)
        self.assertTrue(golden.converged)
        self.assertLess(objective(np.array([golden.step_size])), 1e-8)
        for search in (golden, backtracking):
            self.assertTrue(search.iterations)
            for record in search.iterations:
                assert_allclose(record.point, [record.step_size], atol=1e-12)
                self.assertIsNotNone(record.objective)
                self.assertAlmostEqual(record.objective, objective(record.point), places=10)
        self.assertGreater(backtracking.step_size, 0.0)
        self.assertTrue(backtracking.converged)
        self.assertLessEqual(
            objective(np.array([backtracking.step_size])),
            4.0 - 0.3 * backtracking.step_size * 4.0 + 1e-12,
        )

    def test_compact_gaussian_process_and_acquisitions(self) -> None:
        """The Gaussian process (GP) interpolates data and next-evaluation scores match known
                Gaussian means
        and variances.

                Gaussian means and variances give literal improvement references. Positive variance
                represents uncertain predictions; zero variance represents one fixed predicted
                value.
        """

        points = np.array([[-1.0], [0.0], [1.0]])
        values = points[:, 0] ** 2
        model = GaussianProcess(points, values, length_scale=0.5, noise=1e-10)
        prediction = model.predict(points)
        assert_allclose(prediction.mean, values, atol=1e-7)

        class ControlledPrediction:
            """Use supplied query coordinates as controlled acquisition prediction moments."""

            def predict(
                self, points: np.ndarray, *, uncertainty_kind: str = "response"
            ) -> GaussianProcessPrediction:
                """Use each query row as a supplied mean and standard deviation."""
                return GaussianProcessPrediction(points[:, 0], points[:, 1])

        queries = np.array([[-1.0, 1.0], [-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        controlled = ControlledPrediction()
        # For unit Gaussian uncertainty and improvement one, expected improvement is EI = Phi(1) +
        # phi(1).
        assert_allclose(
            expected_improvement(queries, controlled, current_best=0.0),
            [1.0833154705876864, 1.0, 0.0, 0.0],
            atol=1e-12,
        )
        assert_allclose(
            probability_of_improvement(queries, controlled, current_best=0.0),
            [0.8413447460685429, 1.0, 0.0, 0.0],
            atol=1e-12,
        )

    def test_gaussian_process_hyperparameter_fit_improves_likelihood(self) -> None:
        """Log-space fitting keeps parameters positive and improves a poor fixed model.

        Logarithmic parameter coordinates enforce positivity during likelihood optimization.
        """

        points = np.linspace(-2.0, 2.0, 15).reshape(-1, 1)
        values = np.sin(2.5 * points[:, 0])
        fixed = GaussianProcess(points, values, length_scale=50.0, noise=0.5)
        fitted = GaussianProcess.fit(
            points,
            values,
            length_scale=50.0,
            noise=0.5,
            length_scale_bounds=(0.05, 100.0),
            noise_bounds=(1e-10, 1.0),
            max_iterations=100,
        )
        self.assertGreater(fitted.length_scale, 0.0)
        self.assertGreater(fitted.noise, 0.0)
        self.assertGreater(fitted.log_marginal_likelihood(), fixed.log_marginal_likelihood())


if __name__ == "__main__":
    unittest.main()
