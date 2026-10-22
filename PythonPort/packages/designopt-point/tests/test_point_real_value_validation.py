"""Check real-value validation before numeric conversion at point optimization boundaries.

Each boundary receives one complex128 array whose conversion to float would drop the imaginary
part; every boundary calls the same core rule, whose own tests cover the other complex forms.
Real object arrays exercise accepted inputs and the meanings of infinite or unavailable values.
Analytic optima check that validation preserves valid numerical behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest

from designopt.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designopt.point.coefficients import (
    AffineCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
)
from designopt.point.differentiation import (
    bfgs_hessian_update,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
)
from designopt.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    ScalarizationOptions,
    evaluate_optimization_constraint,
    logarithmic_barrier,
    scalarize_linear,
)
from designopt.point.least_squares import LeastSquaresOptions, LeastSquaresProblem
from designopt.point.line_search import (
    BacktrackingOptions,
    GoldenSectionOptions,
    backtracking_search,
)
from designopt.point.methods.bayesian_optimization import BayesianOptions
from designopt.point.methods.gauss_newton import gauss_newton
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designopt.point.methods.modified_newton import ModifiedNewtonOptions, modified_newton
from designopt.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designopt.point.methods.sequential_linear_programming import absolute_move_limits
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.options import FeasibleStartOptions, LocalOptions, PopulationOptions
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.program_models import LinearProgram, QuadraticProgram
from designopt.point.workflow_dispatch import solve
from designopt.point.workflow_mapping import optimize_performance_score


@pytest.fixture
def complex_value() -> np.ndarray:
    """Return one complex128 array whose conversion to float would drop the imaginary part.

    NumPy converts complex values to float with only a warning, so a missing check would
    silently lose ``2j``. One form per boundary is enough: every boundary calls the same core
    real-value rule, whose own tests cover the zero-imaginary and object-array forms.
    """
    return np.array([1.0 + 2.0j], dtype=np.complex128)


def _problem(
    objective: Callable = lambda points: (points[:, 0] - 2.0) ** 2,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Provide one controlled, finite one-variable problem for callback tests."""
    return OptimizationProblem.from_bounds(objective, [0.0], [-3.0], [3.0], constraints=constraints)


@pytest.mark.parametrize("boundary", ["objective", "inequality", "equality", "combined"])
def test_model_callbacks_reject_raw_complex_values(
    complex_value: np.ndarray, boundary: str
) -> None:
    """Objective and both nonlinear residual paths reject the callback's original NumPy element type
    (dtype).
    """
    if boundary == "objective":
        evaluator = ObjectiveEvaluator(_problem(lambda points: complex_value))

        def operation() -> object:
            return evaluator.evaluate([[0.0]])

        token = "objective"
    else:
        token = "equality" if boundary == "equality" else "inequality"

        def callback(points: np.ndarray) -> np.ndarray:
            return complex_value

        constraints = (
            NonlinearConstraints(combined=lambda points: (complex_value, np.empty((1, 0))))
            if boundary == "combined"
            else NonlinearConstraints(**{boundary: callback})
        )

        def operation() -> object:
            return constraints.evaluate([[0.0]])

    with pytest.raises(ValueError, match=token):
        operation()


def test_least_squares_rejects_complex_residual_and_analytic_jacobian(
    complex_value: np.ndarray,
) -> None:
    """Residual costs and analytic derivatives never discard an imaginary component."""
    residual_problem = LeastSquaresProblem(lambda points: complex_value.reshape(1, 1), [0.0])
    with pytest.raises(ValueError, match="residual"):
        residual_problem.evaluate_residuals([[0.0]])
    jacobian_problem = LeastSquaresProblem(
        lambda points: points - 2.0,
        [0.0],
        jacobian=lambda point: complex_value.reshape(1, 1),
    )
    with pytest.raises(ValueError, match="jacobian"):
        gauss_newton(jacobian_problem)


@pytest.mark.parametrize(
    "policy", ["scalarizer", "inequality_penalty", "equality_penalty", "inequality_barrier"]
)
def test_merit_callbacks_reject_raw_complex_output(complex_value: np.ndarray, policy: str) -> None:
    """All custom scalarization, penalty and barrier outputs are real-only."""
    constraints = NonlinearConstraints(
        inequality=lambda points: -np.ones((len(points), 1)),
        equality=lambda points: np.zeros((len(points), 1)),
    )
    problem = _problem(
        lambda points: np.column_stack((points[:, 0], points[:, 0] + 1)), constraints
    )
    options = EvaluationOptions(penalty_constant=1.0, **{policy: lambda *args: complex_value})
    with pytest.raises(ValueError, match=policy):
        ObjectiveEvaluator(problem, options=options).evaluate([[0.0]])


@pytest.mark.parametrize(
    "boundary",
    [
        "lower",
        "upper",
        "initial_design",
        "inequality_matrix",
        "inequality_rhs",
        "equality_matrix",
        "equality_rhs",
        "inequality",
        "equality",
        "linear",
        "quadratic",
        "constant",
    ],
)
def test_problem_and_coefficient_inputs_reject_complex_before_conversion(
    complex_value: np.ndarray,
    boundary: str,
) -> None:
    """Bounds, starts and both affine (linear terms plus a constant) constraint forms preserve the
    real-only rules.
    """
    if boundary in {"lower", "upper"}:

        def operation() -> object:
            return Bounds(**{"lower": [-3.0], "upper": [3.0], boundary: complex_value})
    elif boundary == "initial_design":

        def operation() -> object:
            return OptimizationProblem.from_bounds(
                lambda points: points[:, 0], complex_value, [-3.0], [3.0]
            )
    elif boundary in {"inequality", "equality"}:

        def operation() -> object:
            return ConstraintValues(
                **{
                    "inequality": np.zeros((1, 1)),
                    "equality": np.zeros((1, 1)),
                    boundary: complex_value.reshape(1, 1),
                }
            )
    elif boundary in {"linear", "constant"}:

        def operation() -> object:
            return LinearProgram(
                **{
                    "linear": [1.0],
                    "constant": 0.0,
                    "bounds": Bounds([-3.0], [3.0]),
                    boundary: complex_value,
                }
            )
    elif boundary == "quadratic":

        def operation() -> object:
            return QuadraticProgram(complex_value.reshape(1, 1), [0.0], 0.0, Bounds([-3.0], [3.0]))
    else:
        value = complex_value.reshape(1, 1) if boundary.endswith("matrix") else complex_value
        # Construct the tested branch once. Use valid data for the other branch.
        inputs = {
            "dimension": 1,
            "inequality_matrix": [[1.0]],
            "inequality_rhs": [2.0],
            "equality_matrix": [[1.0]],
            "equality_rhs": [0.0],
            boundary: value,
        }

        def operation() -> object:
            return LinearConstraints(**inputs)

    with pytest.raises(ValueError, match=boundary):
        operation()


@pytest.mark.parametrize("field", ["weights", "normalization", "nominal", "lower", "upper"])
def test_scalarization_array_options_reject_complex(complex_value: np.ndarray, field: str) -> None:
    """Target arrays that permit NaN or infinity markers still require raw real numeric values."""
    with pytest.raises(ValueError, match=field):
        ScalarizationOptions(**{field: complex_value})


@pytest.mark.parametrize(
    "factory,field",
    [
        (LocalOptions, "objective_tolerance"),
        (PopulationOptions, "population_tolerance"),
        (LeastSquaresOptions, "jacobian_step"),
        (GoldenSectionOptions, "sectioning_relative_tolerance"),
        (BacktrackingOptions, "sufficient_decrease_fraction"),
        (EvaluationOptions, "penalty_constant"),
        (EvaluationOptions, "equality_lagrange"),
        (BayesianOptions, "objective_threshold"),
    ],
)
def test_scalar_controls_reject_complex_even_when_imaginary_part_is_zero(
    complex_value: np.ndarray,
    factory: Callable,
    field: str,
) -> None:
    """Scalar options validate the raw representation before domain comparisons."""
    with pytest.raises(ValueError, match=field):
        factory(**{field: complex_value})


def test_bayesian_hyperparameter_bounds_reject_complex(complex_value: np.ndarray) -> None:
    """Tuple-valued hyperparameter bounds reject complex endpoints before normalization."""
    with pytest.raises(ValueError, match="length_scale_bounds"):
        BayesianOptions(length_scale_bounds=np.repeat(complex_value, 2))


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_numerical_derivatives_reject_complex_callback_values(
    complex_value: np.ndarray,
    derivative: Callable,
) -> None:
    """Both Jacobian and Hessian evaluation probes validate their callback outputs."""
    with pytest.raises(ValueError, match="function"):
        derivative(lambda point: complex_value, [0.0])


@pytest.mark.parametrize("boundary", ["gradient_function", "hessian_function"])
def test_native_local_derivatives_reject_complex(complex_value: np.ndarray, boundary: str) -> None:
    """Caller-supplied first and second derivatives cannot enter a real direction assembly."""
    value = complex_value.reshape(1, 1) if boundary == "hessian_function" else complex_value
    with pytest.raises(ValueError, match=boundary):
        modified_newton(
            _problem(),
            options=ModifiedNewtonOptions(max_iterations=1),
            **{boundary: lambda *args: value},
        )


def test_constrained_jacobian_rejects_complex(complex_value: np.ndarray) -> None:
    """The inequality/equality analytic Jacobian boundary shares the raw-real guard."""
    problem = _problem(constraints=NonlinearConstraints(inequality=lambda points: points - 1.0))
    with pytest.raises(ValueError, match="jacobian_function"):
        sequential_quadratic_programming(
            problem,
            options=SqpOptions(max_iterations=1),
            jacobian_function=lambda *args: (complex_value.reshape(1, 1), np.empty((0, 1))),
        )


@pytest.mark.parametrize("boundary", ["gradient", "hessian"])
def test_scipy_derivatives_reject_complex(complex_value: np.ndarray, boundary: str) -> None:
    """solver derivative adapters validate the original user callback outputs."""
    value = complex_value.reshape(1, 1) if boundary == "hessian" else complex_value
    problem = OptimizationProblem.from_bounds(
        lambda points: (points[:, 0] - 2) ** 2, [0.0], [-np.inf], [np.inf]
    )
    kwargs = {
        "gradient": lambda point: np.array([2 * (point[0] - 2)]),
        "hessian": lambda point: np.array([[2.0]]),
    }
    kwargs[boundary] = lambda point: value
    with pytest.raises(ValueError, match=boundary):
        scipy_minimize(problem, options=ScipyMinimizeOptions(method="trust-constr", **kwargs))


def test_line_search_objective_rejects_complex(complex_value: np.ndarray) -> None:
    """Trial objective values reject complex representations before accumulation."""
    with pytest.raises(ValueError, match="objective"):
        backtracking_search(lambda point: complex_value, [0.0], [1.0], 1.0, gradient=[-1.0])


def test_quasi_newton_hessian_rejects_complex(complex_value: np.ndarray) -> None:
    """Validate supplied Hessians before real Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates."""
    with pytest.raises(ValueError, match="hessian"):
        bfgs_hessian_update(complex_value.reshape(1, 1), [1.0], [1.0])


def test_absolute_move_limits_reject_complex(complex_value: np.ndarray) -> None:
    """Move-limit data cannot discard a complex component during conversion."""
    with pytest.raises(ValueError, match="move_limit"):
        absolute_move_limits([0.0], complex_value, [-3.0], [3.0])


@pytest.mark.parametrize(
    "boundary", ["fitness_function", "crossover_function", "mutation_function"]
)
def test_genetic_callbacks_reject_complex_design_and_fitness(
    complex_value: np.ndarray,
    boundary: str,
) -> None:
    """Complex offspring and fitness are rejected before assignment into real arrays."""
    kwargs = {
        "fitness_function": lambda values: np.ones(len(values)),
        "selection_function": lambda *args: np.array([[0, 1]]),
    }
    if boundary == "fitness_function":
        kwargs[boundary] = lambda values: np.repeat(complex_value, len(values))
    elif boundary == "crossover_function":
        kwargs[boundary] = lambda *args, **fitness: (
            complex_value.reshape(1, 1),
            np.zeros((1, 1)),
        )
    else:
        kwargs[boundary] = lambda parents, *args: np.full(
            parents.shape, complex_value[0], dtype=complex_value.dtype
        )
    with pytest.raises(ValueError, match=boundary):
        genetic_algorithm(
            _problem(),
            options=GeneticAlgorithmOptions(
                max_iterations=1,
                population_size=2,
                crossover_rate=1.0,
                mutation_rate=1.0,
                rng=np.random.default_rng(3),
            ),
            **kwargs,
        )


def test_sampling_callback_rejects_complex_designs(complex_value: np.ndarray) -> None:
    """Reject complex sampling callback designs before assignment to real arrays."""
    with pytest.raises(ValueError, match="sampler"):
        sampling_optimization(
            _problem(),
            options=SamplingOptions(max_evaluations=1),
            sampling_function=lambda *args: complex_value.reshape(1, 1),
        )


def test_coefficient_callbacks_and_records_reject_complex(complex_value: np.ndarray) -> None:
    """Extracted models and explicit coefficient records keep real numerical data."""
    with pytest.raises(ValueError, match="output"):
        extract_affine_coefficients(lambda points: np.repeat(complex_value, len(points)), 1)
    with pytest.raises(ValueError, match="linear"):
        AffineCoefficients(complex_value.reshape(1, 1), [0.0])
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticCoefficients([[1.0]], [0.0], complex_value.reshape(1, 1, 1))


@pytest.mark.parametrize("logging", [False, True])
@pytest.mark.parametrize("raw", [np.array([1.0 + 0j]), np.array([1.0j], dtype=object)])
def test_logging_preserves_raw_real_objective_rejection(logging: bool, raw: np.ndarray) -> None:
    """Logged and unlogged workflow routes reject identical complex outputs."""
    problem = OptimizationProblem(lambda points: raw, [[0.0]], Bounds([-1.0], [1.0]))
    with pytest.raises(ValueError, match="objective"):
        solve(
            problem,
            "scipy-minimize",
            log_evaluations=logging,
            feasible_start=FeasibleStartOptions(),
            return_best_feasible=True,
        )


@pytest.mark.parametrize("raw", [np.array([0.0 + 0j]), np.array([0j], dtype=object)])
def test_mapped_bound_validation_rejects_complex_before_conversion(raw: np.ndarray) -> None:
    """Mapped bounds use the same raw real rules as ordinary point bounds."""

    class Evaluator:
        def evaluate(self, points: np.ndarray) -> np.ndarray:
            raise AssertionError("bound validation must run first")

    with pytest.raises(ValueError, match="lower"):
        optimize_performance_score(Evaluator(), [0.5], raw, [1.0])


def test_scalar_option_conversion_keeps_a_real_infinite_sentinel() -> None:
    """A real object -inf threshold means no threshold, and conversion keeps it as -inf.

    Each option owns its finiteness rule. A NaN threshold has no meaning, so the option rejects it.
    """
    options = SamplingOptions(objective_threshold=np.array([-np.inf], dtype=object))
    assert np.isneginf(options.objective_threshold)
    with pytest.raises(ValueError, match="objective_threshold"):
        SamplingOptions(objective_threshold=np.array([np.nan], dtype=object))


def test_real_object_least_squares_attains_the_analytic_minimum() -> None:
    """Real object residuals and Jacobians retain the least-squares solution."""
    problem = LeastSquaresProblem(
        lambda points: np.array(points - 2.0, dtype=object),
        np.array([0.0], dtype=object),
        jacobian=lambda point: np.array([[1.0]], dtype=object),
    )
    result = gauss_newton(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [2.0], atol=1e-9, rtol=0.0)
    assert result.objective_value == pytest.approx(0.0, abs=1e-16)


def test_real_bounds_and_scalarization_keep_sentinel_policies() -> None:
    """Infinite bounds and inactive target columns keep their defined meaning."""
    assert Bounds([-np.inf], [np.inf]).contains([[1e100]])[0]
    options = ScalarizationOptions(
        nominal=[np.nan, np.nan], lower=[-np.inf, np.nan], upper=[np.inf, np.nan]
    )
    values = scalarize_linear(np.array([[2.0, 3.0]], dtype=object), options)
    np.testing.assert_allclose(values, [3.0], atol=1e-12, rtol=0.0)


def test_real_object_barrier_keeps_boundary_infinity() -> None:
    """A real object zero residual remains the logarithmic barrier boundary.

    The logarithmic barrier diverges at a zero residual and forbids positive residuals.
    """
    assert np.isposinf(logarithmic_barrier(np.array([[0.0]], dtype=object))[0])


def test_real_object_constraint_callback_keeps_absent_equality_channel() -> None:
    """Real object residuals normalize without inventing equality requirements."""
    inequality, equality, single = evaluate_optimization_constraint(
        lambda points: np.array([[-1.0]], dtype=object), [[0.0]]
    )
    np.testing.assert_allclose(inequality, [[-1.0]], atol=1e-12, rtol=0.0)
    assert equality.shape == (1, 0)
    assert single


def test_real_validation_preserves_existing_finite_domains() -> None:
    """Allowed sentinels do not relax finiteness required for designs and objective models."""
    with pytest.raises(ValueError, match="initial_design"):
        LeastSquaresProblem(lambda points: points, [np.nan])
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(_problem(lambda points: [np.inf])).evaluate([[0.0]])
    with pytest.raises(ValueError, match="bounds"):
        Bounds([np.nan], [1.0])
    with pytest.raises(ValueError, match="weights"):
        ScalarizationOptions(weights=[np.inf])
