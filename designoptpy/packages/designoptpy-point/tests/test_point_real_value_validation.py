# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check real-value validation before numeric conversion at point optimization boundaries.

Each boundary receives one complex128 array whose conversion to float would drop the imaginary
part. Every boundary calls the same core rule, whose own tests cover the other complex forms.
Real object arrays exercise accepted inputs and the meanings of infinite or unavailable values.
Analytic optima check that validation preserves valid numerical behavior.
Narrow NumPy integer work limits must keep their loop counts after normalization.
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
from designoptpy.point.options import FeasibleStartOptions, LocalOptions, PopulationOptions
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
    """Return one complex128 array whose conversion to float would drop the imaginary
    part.

    This function takes no arguments.

    Returns
    -------
    NDArray[np.complex128]
        One-dimensional complex128 array [1 + 2j], shape (1,).

    Notes
    -----
    NumPy converts complex values to float with only a warning, so a missing check
    would silently lose ``2j``. One form per boundary is enough: every boundary
    calls the same core real-value rule, whose own tests cover the zero-imaginary
    and object-array forms.

    The literal output is ``np.array([1.0 + 2j], dtype=np.complex128)``.
    """
    return np.array([1.0 + 2.0j], dtype=np.complex128)


def _problem(
    objective: Callable[[FloatArray], ArrayLike] = lambda points: (points[:, 0] - 2.0) ** 2,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Provide one controlled, finite one-variable problem for callback tests.

    Parameters
    ----------
    objective : Callable[[FloatArray], ArrayLike]
        Objective callback evaluated on design rows; None selects the fixture's sum-
        of-squares default.
    constraints : NonlinearConstraints | None
        Optional nonlinear residual callbacks. None creates no nonlinear
        requirements.

    Returns
    -------
    OptimizationProblem
        Controlled problem with the stated objective, coordinate domain, and
        optional constraints.

    Notes
    -----
    The domain is [-3, 3], started at zero. Without an override, the objective (x -
    2)**2 has its zero minimum at two.
    """
    return OptimizationProblem.from_bounds(objective, [0.0], [-3.0], [3.0], constraints=constraints)


@pytest.mark.parametrize("boundary", ["objective", "inequality", "equality", "combined"])
def test_model_callbacks_reject_raw_complex_values(
    complex_value: NDArray[np.complex128], boundary: str
) -> None:
    """Objective and both nonlinear residual paths reject the callback's original NumPy
    element type (dtype).

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    boundary : str
        Selected input or callback boundary that must reject the raw complex
        fixture. Cases: ``'objective'``, ``'inequality'``, ``'equality'``,
        ``'combined'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent model callbacks from losing imaginary components during float conversion.
    """
    if boundary == "objective":
        evaluator = ObjectiveEvaluator(_problem(lambda points: complex_value))

        def operation() -> tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]:
            """Evaluate a raw complex objective through the scalar evaluator.

            This function takes no arguments.

            Returns
            -------
            tuple[FloatArray, tuple[ObjectiveEvaluation, ...]]
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.

            The literal output is ``evaluator.evaluate([[0.0]])``.
            """
            return evaluator.evaluate([[0.0]])

        token = "objective"
    else:
        token = "equality" if boundary == "equality" else "inequality"

        def callback(points: FloatArray) -> NDArray[np.complex128]:
            """Return the captured complex fixture as a nonlinear residual.

            Parameters
            ----------
            points : FloatArray
                Finite real design rows, shape (n_rows, 1), for the stated polynomial or
                residual callback.

            Returns
            -------
            NDArray[np.complex128]
                Captured complex residual [1 + 2j], shape (1,), regardless of the unused
                design values.

            Notes
            -----
            Only a single-row query is used. Returning the original complex array tests
            validation before any float conversion.
            """
            return complex_value

        constraints = (
            NonlinearConstraints(combined=lambda points: (complex_value, np.empty((1, 0))))
            if boundary == "combined"
            else NonlinearConstraints(**{boundary: callback})
        )

        def operation() -> ConstraintValues:
            """Evaluate the selected raw complex nonlinear residuals.

            This function takes no arguments.

            Returns
            -------
            ConstraintValues
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
            return constraints.evaluate([[0.0]])

    with pytest.raises(ValueError, match=token):
        operation()


def test_least_squares_rejects_complex_residual_and_analytic_jacobian(
    complex_value: NDArray[np.complex128],
) -> None:
    """Residual costs and analytic derivatives never discard an imaginary component.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent residual or Jacobian conversion from dropping imaginary components.
    """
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
    """All custom scalarization, penalty and barrier outputs are real-only.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    policy : str
        Scalarizer, penalty, or barrier callback replaced with controlled complex
        output. Cases: ``'scalarizer'``, ``'inequality_penalty'``,
        ``'equality_penalty'``, ``'inequality_barrier'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent complex scalarizer, penalty, or barrier output in real merit arithmetic.
    """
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
    """Bounds, starts and both affine (linear terms plus a constant) constraint forms
    preserve the real-only rules.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    boundary : str
        Selected input or callback boundary that must reject the raw complex
        fixture. Cases: ``'lower'``, ``'upper'``, ``'initial_design'``,
        ``'inequality_matrix'``, ``'inequality_rhs'``, ``'equality_matrix'``,
        ``'equality_rhs'``, ``'inequality'``, ``'equality'``, ``'linear'``,
        ``'quadratic'``, ``'constant'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent complex problem data from being accepted after lossy real conversion.
    """
    if boundary in {"lower", "upper"}:

        def operation() -> Bounds:
            """Construct bounds with a complex lower or upper input.

            This function takes no arguments.

            Returns
            -------
            Bounds
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
            return Bounds(**{"lower": [-3.0], "upper": [3.0], boundary: complex_value})
    elif boundary == "initial_design":

        def operation() -> OptimizationProblem:
            """Construct a bounded problem with a complex initial design.

            This function takes no arguments.

            Returns
            -------
            OptimizationProblem
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
            return OptimizationProblem.from_bounds(
                lambda points: points[:, 0], complex_value, [-3.0], [3.0]
            )
    elif boundary in {"inequality", "equality"}:

        def operation() -> ConstraintValues:
            """Construct constraint values with complex constraint residuals.

            This function takes no arguments.

            Returns
            -------
            ConstraintValues
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
            return ConstraintValues(
                **{
                    "inequality": np.zeros((1, 1)),
                    "equality": np.zeros((1, 1)),
                    boundary: complex_value.reshape(1, 1),
                }
            )
    elif boundary in {"linear", "constant"}:

        def operation() -> LinearProgram:
            """Construct a linear program with a complex linear or constant input.

            This function takes no arguments.

            Returns
            -------
            LinearProgram
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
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
            """Construct a quadratic program with a complex Hessian input.

            This function takes no arguments.

            Returns
            -------
            QuadraticProgram
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.

            The literal output is ``QuadraticProgram(complex_value.reshape(1, 1), [0.0],
            0.0, Bounds([-3.0], [3.0]))``.
            """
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
            """Construct affine constraints with one complex matrix or right-hand side.

            This function takes no arguments.

            Returns
            -------
            LinearConstraints
                Validated output if the intentionally complex input is unexpectedly
                accepted; the enclosing test expects ValueError.

            Notes
            -----
            Complex numerical data cannot represent this real optimization model. Validation
            must reject it before a float conversion discards its imaginary component.
            """
            return LinearConstraints(**inputs)

    with pytest.raises(ValueError, match=boundary):
        operation()


@pytest.mark.parametrize("field", ["weights", "normalization", "nominal", "lower", "upper"])
def test_scalarization_array_options_reject_complex(
    complex_value: NDArray[np.complex128], field: str
) -> None:
    """Target arrays that permit NaN or infinity markers still require raw real numeric
    values.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    field : str
        Option field whose raw complex input must fail validation. Cases:
        ``'weights'``, ``'normalization'``, ``'nominal'``, ``'lower'``, ``'upper'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent scalarization sentinel policies from permitting complex target arrays.
    """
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
    """Scalar options validate the raw representation before domain comparisons.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    factory : type
        Options constructor selected by pytest to validate the accompanying invalid
        control. Cases: ``LocalOptions``, ``PopulationOptions``,
        ``LeastSquaresOptions``, ``GoldenSectionOptions``, ``BacktrackingOptions``,
        ``EvaluationOptions``, ``BayesianOptions``.
    field : str
        Option field whose raw complex input must fail validation. Cases:
        ``'objective_tolerance'``, ``'population_tolerance'``, ``'jacobian_step'``,
        ``'sectioning_relative_tolerance'``, ``'sufficient_decrease_fraction'``,
        ``'penalty_constant'``, ``'equality_lagrange'``, ``'objective_threshold'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The shared complex fixture contains 1 + 2j. This case checks raw conversion with
    a nonzero imaginary part.

    Regression: Prevent scalar option conversion from losing nonzero imaginary components.
    """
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
    """Both Jacobian and Hessian evaluation probes validate their callback outputs.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    derivative : Callable[..., FloatArray]
        Numerical derivative function selected from gradient, Jacobian, and Hessian
        evaluation. Cases: ``finite_difference_gradient``,
        ``finite_difference_jacobian``, ``finite_difference_hessian``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent numerical derivatives from silently converting complex output to real.
    """
    with pytest.raises(ValueError, match="function"):
        derivative(lambda point: complex_value, [0.0])


@pytest.mark.parametrize("boundary", ["gradient_function", "hessian_function"])
def test_native_local_derivatives_reject_complex(
    complex_value: NDArray[np.complex128], boundary: str
) -> None:
    """Caller-supplied first and second derivatives cannot enter a real direction
    assembly.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    boundary : str
        Selected input or callback boundary that must reject the raw complex
        fixture. Cases: ``'gradient_function'``, ``'hessian_function'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent complex analytic local derivatives from entering real search directions.
    """
    value = complex_value.reshape(1, 1) if boundary == "hessian_function" else complex_value
    with pytest.raises(ValueError, match=boundary):
        modified_newton(
            _problem(),
            options=LocalOptions(max_iterations=1),
            **{boundary: lambda *args: value},
        )


def test_constrained_jacobian_rejects_complex(complex_value: NDArray[np.complex128]) -> None:
    """The inequality/equality analytic Jacobian boundary shares the raw-real guard.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent complex constraint Jacobians from entering constrained step models.
    """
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
    """solver derivative adapters validate the original user callback outputs.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    boundary : str
        Selected input or callback boundary that must reject the raw complex
        fixture. Cases: ``'gradient'``, ``'hessian'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent SciPy derivative adapters from converting complex user output to real.
    """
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
    """Trial objective values reject complex representations before accumulation.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent line-search objective conversion from discarding an imaginary component.
    """
    with pytest.raises(ValueError, match="objective"):
        backtracking_search(
            lambda point: complex_value, [0.0], [1.0], 1.0, directional_derivative=-1.0
        )


def test_damped_bfgs_update_rejects_complex_hessian(complex_value: NDArray[np.complex128]) -> None:
    """Validate supplied Hessians before real damped Broyden-Fletcher-Goldfarb-Shanno
    updates.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent damped BFGS from converting a supplied complex Hessian to real.
    """
    with pytest.raises(ValueError, match="hessian"):
        damped_bfgs_hessian_update(complex_value.reshape(1, 1), [1.0], [1.0])


def test_absolute_move_limits_reject_complex(complex_value: NDArray[np.complex128]) -> None:
    """Move-limit data cannot discard a complex component during conversion.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent move-limit conversion from discarding a complex distance.
    """
    with pytest.raises(ValueError, match="move_limit"):
        absolute_move_limits([0.0], complex_value, [-3.0], [3.0])


@pytest.mark.parametrize(
    "boundary", ["fitness_function", "crossover_function", "mutation_function"]
)
def test_genetic_callbacks_reject_complex_design_and_fitness(
    complex_value: NDArray[np.complex128],
    boundary: str,
) -> None:
    """Complex offspring and fitness are rejected before assignment into real arrays.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.
    boundary : str
        Selected input or callback boundary that must reject the raw complex
        fixture. Cases: ``'fitness_function'``, ``'crossover_function'``,
        ``'mutation_function'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent genetic offspring or fitness from losing imaginary components.
    """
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
    """Reject complex sampling callback designs before assignment to real arrays.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent a custom sampler from placing complex designs into real population storage.
    """
    with pytest.raises(ValueError, match="sampler"):
        sampling_optimization(
            _problem(),
            options=SamplingOptions(max_evaluations=1),
            sampling_function=lambda *args: complex_value.reshape(1, 1),
        )


def test_coefficient_callbacks_and_records_reject_complex(
    complex_value: NDArray[np.complex128],
) -> None:
    """Extracted models and explicit coefficient records keep real numerical data.

    Parameters
    ----------
    complex_value : NDArray[np.complex128]
        Complex128 fixture containing [1 + 2j]; its imaginary component must survive
        until rejection.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent extracted models or coefficient records from accepting complex data.
    """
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
    """Logged and unlogged workflow routes reject identical complex outputs.

    Parameters
    ----------
    logging : bool
        Whether solve retains evaluation logs while applying the same raw-value
        validation. Cases: ``False``, ``True``.
    raw : NDArray[np.complex128] | NDArray[np.object_]
        Complex numeric or object array supplied before any real conversion,
        including zero imaginary parts. Cases: ``np.array([1.0 + 0j])``,
        ``np.array([1j], dtype=object)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent evaluation logging from bypassing raw complex-objective validation.
    """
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
    """Mapped bounds use the same raw real rules as ordinary point bounds.

    Parameters
    ----------
    raw : NDArray[np.complex128] | NDArray[np.object_]
        Complex numeric or object array supplied before any real conversion,
        including zero imaginary parts. Cases: ``np.array([0.0 + 0j])``,
        ``np.array([0j], dtype=object)``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Real optimization arithmetic requires real inputs. NumPy float conversion can
    discard an imaginary component, so validation must inspect the original
    representation first.

    Regression: Prevent complex mapped bounds from reaching conversion or model evaluation.
    """

    class Evaluator:
        """Fail if invalid mapped bounds reach model evaluation."""

        def evaluate(self, points: FloatArray) -> NoReturn:
            """Fail if bound validation allows a mapped model evaluation.

            Parameters
            ----------
            points : FloatArray
                Finite real design rows, shape (n_rows, 1), for the stated polynomial or
                residual callback.

            Returns
            -------
            None
                This callback never returns.

            Raises
            ------
            AssertionError
                Any invocation means that validation failed to reject the input first.

            Notes
            -----
            Any call means that invalid complex bounds reached the model before rejection.
            """
            raise AssertionError("bound validation must run first")

    with pytest.raises(ValueError, match="lower"):
        optimize_performance_score(Evaluator(), [0.5], raw, [1.0])


def test_scalar_option_conversion_keeps_a_real_infinite_sentinel() -> None:
    """A real object -inf threshold means no threshold, and conversion keeps it as
    -inf.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each option owns its finiteness rule. A NaN threshold has no meaning, so the
    option rejects it.

    Regression: Prevent lost infinite thresholds or accepted meaningless NaN thresholds.
    """
    options = SamplingOptions(objective_threshold=np.array([-np.inf], dtype=object))
    assert np.isneginf(options.objective_threshold)
    with pytest.raises(ValueError, match="objective_threshold"):
        SamplingOptions(objective_threshold=np.array([np.nan], dtype=object))


def test_narrow_numpy_integer_limits_keep_their_loop_counts() -> None:
    """An ``int8`` work limit at its maximum, 127, runs the loops of the built-in integer 127.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    In ``int8`` arithmetic, 127 + 1 wraps to -128. A solver that kept the NumPy integer and
    computed ``max_iterations + 1`` would run no loop. Backtracking on x**2 from x = 1 along -1
    accepts the unit step at its first trial, because it reaches the minimizer x = 0. A stop
    callback that always returns True ends differential evolution after one generation.

    Regression: Prevent fixed-width integer overflow from skipping solver or line-search loops.
    """
    limit = np.int8(127)
    search = backtracking_search(
        lambda point: float(point[0] ** 2),
        [1.0],
        [-1.0],
        1.0,
        directional_derivative=-2.0,
        options=BacktrackingOptions(max_iterations=limit),
    )
    assert search.converged
    result = differential_evolution(
        _problem(),
        options=DifferentialEvolutionOptions(
            max_iterations=limit, population_size=4, rng=7, stop_callback=lambda record: True
        ),
    )
    assert result.n_iterations == 1
    assert result.status is OptimizationStatus.STOPPED


def test_real_object_least_squares_attains_the_analytic_minimum() -> None:
    """Real object residuals and Jacobians retain the least-squares solution.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For residual x - 2 and Jacobian one, the least-squares cost has its zero minimum
    at two. A real object representation must preserve that arithmetic.

    Regression: Prevent real object arrays from losing a valid least-squares minimum.
    """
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
    """Infinite bounds and inactive target columns keep their defined meaning.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Outward infinities remove bound faces. NaN target entries mark inactive
    requirements; these sentinels do not make the remaining active output disappear.

    Regression: Prevent real-value checks from changing bound or inactive-target sentinels.
    """
    assert Bounds([-np.inf], [np.inf]).contains([[1e100]])[0]
    options = ScalarizationOptions(
        nominal=[np.nan, np.nan], lower=[-np.inf, np.nan], upper=[np.inf, np.nan]
    )
    values = scalarize_linear(np.array([[2.0, 3.0]], dtype=object), options)
    np.testing.assert_allclose(values, [3.0], atol=1e-12, rtol=0.0)


def test_real_object_barrier_keeps_boundary_infinity() -> None:
    """A real object zero residual remains the logarithmic barrier boundary.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The logarithmic barrier diverges at a zero residual and forbids positive
    residuals.

    Regression: Prevent a real object zero residual from losing its infinite barrier value.
    """
    assert np.isposinf(logarithmic_barrier(np.array([[0.0]], dtype=object))[0])


def test_real_object_constraint_callback_keeps_absent_equality_residuals() -> None:
    """Real object residuals normalize without inventing equality requirements.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A callback returning only inequalities has no equality rows. Normalizing real
    object residuals must preserve an empty equality matrix of shape (1, 0).

    Regression: Prevent a single real object inequality from inventing equality residuals.
    """
    inequality, equality, single = evaluate_optimization_constraint(
        lambda points: np.array([[-1.0]], dtype=object), [[0.0]]
    )
    np.testing.assert_allclose(inequality, [[-1.0]], atol=1e-12, rtol=0.0)
    assert equality.shape == (1, 0)
    assert single


def test_real_validation_preserves_existing_finite_domains() -> None:
    """Allowed sentinels do not relax finiteness required for designs and objective
    models.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Sentinel allowances belong to individual fields. Initial designs, model
    objective values, and scalarization weights still require their own finite-data
    checks.

    Regression: Prevent sentinel policies from relaxing unrelated finite-data requirements.
    """
    with pytest.raises(ValueError, match="initial_design"):
        LeastSquaresProblem(lambda points: points, [np.nan])
    with pytest.raises(ValueError, match="objective"):
        ObjectiveEvaluator(_problem(lambda points: [np.inf])).evaluate([[0.0]])
    with pytest.raises(ValueError, match="bounds"):
        Bounds([np.nan], [1.0])
    with pytest.raises(ValueError, match="weights"):
        ScalarizationOptions(weights=[np.inf])
