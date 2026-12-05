# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check real-value validation before numeric conversion at point optimization boundaries.

Real object arrays, infinite sentinels, and narrow integer work limits keep their meaning.
"""

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import ScipyMinimizeOptions, scipy_minimize
from designoptpy.point.coefficients import (
    AffineCoefficients,
    QuadraticCoefficients,
    extract_affine_coefficients,
)
from designoptpy.point.differentiation import (
    damped_bfgs_hessian_update,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
)
from designoptpy.point.evaluation import (
    EvaluationOptions,
    ObjectiveEvaluator,
    ScalarizationOptions,
    evaluate_optimization_constraint,
    logarithmic_barrier,
    scalarize_linear,
)
from designoptpy.point.least_squares import LeastSquaresOptions, LeastSquaresProblem
from designoptpy.point.line_search import (
    BacktrackingOptions,
    GoldenSectionOptions,
    backtracking_search,
)
from designoptpy.point.methods.bayesian_optimization import BayesianOptions
from designoptpy.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designoptpy.point.methods.gauss_newton import gauss_newton
from designoptpy.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
from designoptpy.point.methods.modified_newton import modified_newton
from designoptpy.point.methods.sampling_optimization import SamplingOptions, sampling_optimization
from designoptpy.point.methods.sequential_linear_programming import absolute_move_limits
from designoptpy.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designoptpy.point.options import (
    FeasibleStartOptions,
    LocalOptions,
    ModifiedNewtonOptions,
    PopulationOptions,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.program_models import LinearProgram, QuadraticProgram
from designoptpy.point.results import ObjectiveEvaluation, OptimizationStatus
from designoptpy.point.workflow_dispatch import solve
from designoptpy.point.workflow_mapping import optimize_performance_score


@pytest.fixture
def complex_value() -> NDArray[np.complex128]:
    """Return a complex128 array [1 + 2j] whose float conversion would drop ``2j``."""
    # NumPy converts complex to float with only a warning. One form per boundary is enough:
    # every boundary calls the same core rule, whose own tests cover the other complex forms.
    return np.array([1.0 + 2.0j], dtype=np.complex128)


def _problem(
    objective: Callable[[FloatArray], ArrayLike] = lambda points: (points[:, 0] - 2.0) ** 2,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Return a one-variable problem on [-3, 3], started at zero, default objective (x - 2)**2."""
    return OptimizationProblem.from_bounds(objective, [0.0], [-3.0], [3.0], constraints=constraints)


@pytest.mark.parametrize("boundary", ["objective", "inequality", "equality", "combined"])
def test_model_callbacks_reject_raw_complex_values(
    complex_value: NDArray[np.complex128], boundary: str
) -> None:
    """Objective and nonlinear residual callbacks reject raw complex output."""
    if boundary == "objective":
        evaluator = ObjectiveEvaluator(_problem(lambda points: complex_value))

        def operation() -> tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]:
            """Evaluate the complex objective; the test expects ValueError."""
            return evaluator.evaluate([[0.0]])

        token = "objective"
    else:
        token = "equality" if boundary == "equality" else "inequality"

        def callback(points: FloatArray) -> NDArray[np.complex128]:
            """Return the captured complex fixture as a nonlinear residual."""
            return complex_value

        constraints = (
            NonlinearConstraints(combined=lambda points: (complex_value, np.empty((1, 0))))
            if boundary == "combined"
            else NonlinearConstraints(**{boundary: callback})
        )

        def operation() -> ConstraintValues:
            """Evaluate the complex nonlinear residuals; the test expects ValueError."""
            return constraints.evaluate([[0.0]])

    with pytest.raises(ValueError, match=token):
        operation()


def test_least_squares_rejects_complex_residual_and_analytic_jacobian(
    complex_value: NDArray[np.complex128],
) -> None:
    """Least-squares residuals and analytic Jacobians reject complex output."""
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
def test_merit_callbacks_reject_raw_complex_output(
    complex_value: NDArray[np.complex128], policy: str
) -> None:
    """Custom scalarizer, penalty, and barrier callbacks reject complex output."""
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
    complex_value: NDArray[np.complex128],
    boundary: str,
) -> None:
    """Bounds, starts, constraint values, and program coefficients reject complex input."""
    if boundary in {"lower", "upper"}:

        def operation() -> Bounds:
            """Construct bounds with a complex lower or upper input."""
            return Bounds(**{"lower": [-3.0], "upper": [3.0], boundary: complex_value})
    elif boundary == "initial_design":

        def operation() -> OptimizationProblem:
            """Construct a bounded problem with a complex initial design."""
            return OptimizationProblem.from_bounds(
                lambda points: points[:, 0], complex_value, [-3.0], [3.0]
            )
    elif boundary in {"inequality", "equality"}:

        def operation() -> ConstraintValues:
            """Construct constraint values with complex residuals."""
            return ConstraintValues(
                **{
                    "inequality": np.zeros((1, 1)),
                    "equality": np.zeros((1, 1)),
                    boundary: complex_value.reshape(1, 1),
                }
            )
    elif boundary in {"linear", "constant"}:

        def operation() -> LinearProgram:
            """Construct a linear program with a complex linear or constant input."""
            return LinearProgram(
                **{
                    "linear": [1.0],
                    "constant": 0.0,
                    "bounds": Bounds([-3.0], [3.0]),
                    boundary: complex_value,
                }
            )
    elif boundary == "quadratic":

        def operation() -> QuadraticProgram:
            """Construct a quadratic program with a complex Hessian input."""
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

        def operation() -> LinearConstraints:
            """Construct affine constraints with one complex matrix or right-hand side."""
            return LinearConstraints(**inputs)

    with pytest.raises(ValueError, match=boundary):
        operation()


@pytest.mark.parametrize("field", ["weights", "normalization", "nominal", "lower", "upper"])
def test_scalarization_array_options_reject_complex(
    complex_value: NDArray[np.complex128], field: str
) -> None:
    """Scalarization target arrays that permit NaN or infinity still reject complex input."""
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
def test_scalar_controls_reject_complex_before_real_conversion(
    complex_value: NDArray[np.complex128],
    factory: type[LocalOptions]
    | type[PopulationOptions]
    | type[LeastSquaresOptions]
    | type[GoldenSectionOptions]
    | type[BacktrackingOptions]
    | type[EvaluationOptions]
    | type[BayesianOptions],
    field: str,
) -> None:
    """Scalar option fields reject complex input before real conversion and domain checks."""
    with pytest.raises(ValueError, match=field):
        factory(**{field: complex_value})


@pytest.mark.parametrize(
    "derivative",
    [finite_difference_gradient, finite_difference_jacobian, finite_difference_hessian],
)
def test_numerical_derivatives_reject_complex_callback_values(
    complex_value: NDArray[np.complex128],
    derivative: Callable[..., FloatArray],
) -> None:
    """Finite-difference gradient, Jacobian, and Hessian reject complex callback output."""
    with pytest.raises(ValueError, match="function"):
        derivative(lambda point: complex_value, [0.0])


@pytest.mark.parametrize("boundary", ["gradient_function", "hessian_function"])
def test_native_local_derivatives_reject_complex(
    complex_value: NDArray[np.complex128], boundary: str
) -> None:
    """Analytic gradient and Hessian callbacks of modified Newton reject complex output."""
    value = complex_value.reshape(1, 1) if boundary == "hessian_function" else complex_value
    with pytest.raises(ValueError, match=boundary):
        modified_newton(
            _problem(),
            options=ModifiedNewtonOptions(max_iterations=1),
            **{boundary: lambda *args: value},
        )


def test_constrained_jacobian_rejects_complex(complex_value: NDArray[np.complex128]) -> None:
    """Sequential quadratic programming rejects a complex analytic constraint Jacobian."""
    problem = _problem(constraints=NonlinearConstraints(inequality=lambda points: points - 1.0))
    with pytest.raises(ValueError, match="jacobian_function"):
        sequential_quadratic_programming(
            problem,
            options=SqpOptions(max_iterations=1),
            jacobian_function=lambda *args: (complex_value.reshape(1, 1), np.empty((0, 1))),
        )


@pytest.mark.parametrize("boundary", ["gradient", "hessian"])
def test_scipy_derivatives_reject_complex(
    complex_value: NDArray[np.complex128], boundary: str
) -> None:
    """SciPy derivative adapters reject complex gradient and Hessian output."""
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


def test_line_search_objective_rejects_complex(complex_value: NDArray[np.complex128]) -> None:
    """Backtracking line search rejects a complex trial objective value."""
    with pytest.raises(ValueError, match="objective"):
        backtracking_search(
            lambda point: complex_value, [0.0], [1.0], 1.0, directional_derivative=-1.0
        )


def test_damped_bfgs_update_rejects_complex_hessian(complex_value: NDArray[np.complex128]) -> None:
    """Damped Broyden-Fletcher-Goldfarb-Shanno updates reject a complex supplied Hessian."""
    with pytest.raises(ValueError, match="hessian"):
        damped_bfgs_hessian_update(complex_value.reshape(1, 1), [1.0], [1.0])


def test_absolute_move_limits_reject_complex(complex_value: NDArray[np.complex128]) -> None:
    """Absolute move limits reject a complex distance."""
    with pytest.raises(ValueError, match="move_limit"):
        absolute_move_limits([0.0], complex_value, [-3.0], [3.0])


@pytest.mark.parametrize(
    "boundary", ["fitness_function", "crossover_function", "mutation_function"]
)
def test_genetic_callbacks_reject_complex_design_and_fitness(
    complex_value: NDArray[np.complex128],
    boundary: str,
) -> None:
    """Genetic fitness, crossover, and mutation callbacks reject complex output."""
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


def test_sampling_callback_rejects_complex_designs(complex_value: NDArray[np.complex128]) -> None:
    """Sampling optimization rejects complex designs from a custom sampler."""
    with pytest.raises(ValueError, match="sampler"):
        sampling_optimization(
            _problem(),
            options=SamplingOptions(max_evaluations=1),
            sampling_function=lambda *args: complex_value.reshape(1, 1),
        )


def test_coefficient_callbacks_and_records_reject_complex(
    complex_value: NDArray[np.complex128],
) -> None:
    """Affine coefficient extraction and coefficient records reject complex data."""
    with pytest.raises(ValueError, match="output"):
        extract_affine_coefficients(lambda points: np.repeat(complex_value, len(points)), 1)
    with pytest.raises(ValueError, match="linear"):
        AffineCoefficients(complex_value.reshape(1, 1), [0.0])
    with pytest.raises(ValueError, match="quadratic"):
        QuadraticCoefficients([[1.0]], [0.0], complex_value.reshape(1, 1, 1))


@pytest.mark.parametrize("logging", [False, True])
@pytest.mark.parametrize("raw", [np.array([1.0 + 0j]), np.array([1.0j], dtype=object)])
def test_logging_preserves_raw_real_objective_rejection(
    logging: bool, raw: NDArray[np.complex128] | NDArray[np.object_]
) -> None:
    """Logged and unlogged ``solve`` runs reject the same complex objective output."""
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
def test_mapped_bound_validation_rejects_complex_before_conversion(
    raw: NDArray[np.complex128] | NDArray[np.object_],
) -> None:
    """Mapped bounds reject complex input before any model evaluation."""

    class Evaluator:
        """Fail if invalid mapped bounds reach model evaluation."""

        def evaluate(self, points: FloatArray) -> NoReturn:
            """Fail, because bound validation must reject the input first."""
            raise AssertionError("bound validation must run first")

    with pytest.raises(ValueError, match="lower"):
        optimize_performance_score(Evaluator(), [0.5], raw, [1.0])


def test_scalar_option_conversion_keeps_a_real_infinite_sentinel() -> None:
    """A real object -inf threshold stays -inf, and a NaN threshold is rejected."""
    options = SamplingOptions(objective_threshold=np.array([-np.inf], dtype=object))
    assert np.isneginf(options.objective_threshold)
    # A NaN threshold has no meaning, so the option rejects it.
    with pytest.raises(ValueError, match="objective_threshold"):
        SamplingOptions(objective_threshold=np.array([np.nan], dtype=object))


def test_narrow_numpy_integer_limits_keep_their_loop_counts() -> None:
    """An ``int8`` work limit of 127 runs the same loops as the built-in integer 127."""
    # In int8 arithmetic 127 + 1 wraps to -128, so a kept NumPy integer would run no loop.
    limit = np.int8(127)
    # Backtracking on x**2 from x = 1 along -1 accepts the unit step at its first trial.
    search = backtracking_search(
        lambda point: float(point[0] ** 2),
        [1.0],
        [-1.0],
        1.0,
        directional_derivative=-2.0,
        options=BacktrackingOptions(max_iterations=limit),
    )
    assert search.converged
    # A stop callback that always returns True ends the run after one generation.
    result = differential_evolution(
        _problem(),
        options=DifferentialEvolutionOptions(
            max_iterations=limit, population_size=4, rng=7, stop_callback=lambda record: True
        ),
    )
    assert result.n_iterations == 1
    assert result.status is OptimizationStatus.STOPPED


def test_real_object_least_squares_attains_the_analytic_minimum() -> None:
    """Real object residuals and Jacobians keep the least-squares minimum."""
    # Residual x - 2 with Jacobian one has its zero-cost minimum at x = 2.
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
    """Infinite bounds and NaN inactive targets keep their meaning after real-value checks."""
    assert Bounds([-np.inf], [np.inf]).contains([[1e100]])[0]
    # Outward infinities remove bound faces. NaN target entries mark inactive outputs.
    options = ScalarizationOptions(
        nominal=[np.nan, np.nan], lower=[-np.inf, np.nan], upper=[np.inf, np.nan]
    )
    values = scalarize_linear(np.array([[2.0, 3.0]], dtype=object), options)
    np.testing.assert_allclose(values, [3.0], atol=1e-12, rtol=0.0)


def test_real_object_barrier_keeps_boundary_infinity() -> None:
    """A real object zero residual keeps the infinite logarithmic barrier value."""
    assert np.isposinf(logarithmic_barrier(np.array([[0.0]], dtype=object))[0])


def test_real_object_constraint_callback_keeps_absent_equality_residuals() -> None:
    """A real object inequality-only callback yields an empty equality matrix."""
    inequality, equality, single = evaluate_optimization_constraint(
        lambda points: np.array([[-1.0]], dtype=object), [[0.0]]
    )
    np.testing.assert_allclose(inequality, [[-1.0]], atol=1e-12, rtol=0.0)
    assert equality.shape == (1, 0)
    assert single


def test_real_validation_preserves_existing_finite_domains() -> None:
    """Sentinel allowances do not relax finiteness of designs, objectives, bounds, or weights."""
    with pytest.raises(ValueError, match="initial_design"):
        LeastSquaresProblem(lambda points: points, [np.nan])
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(_problem(lambda points: [np.inf])).evaluate([[0.0]])
    with pytest.raises(ValueError, match="bounds"):
        Bounds([np.nan], [1.0])
    with pytest.raises(ValueError, match="weights"):
        ScalarizationOptions(weights=[np.inf])
