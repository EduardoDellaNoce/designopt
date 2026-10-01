"""Numerical extraction of affine and quadratic coefficients.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_samples
from designopt.point.problem import _as_real_array, _as_real_scalar

BatchedFunction = Callable[[FloatArray], object]
FunctionEvaluationAdapter = Callable[[BatchedFunction, FloatArray], object]


@dataclass(frozen=True, slots=True)
class FunctionEvaluation:
    """Adapter return carrying numerical values and evaluator-specific metadata."""

    values: object
    metadata: object | None = None


@dataclass(frozen=True, slots=True)
class CoefficientEvaluation(ImmutableArrayRecord):
    """Structured probe points, normalized callback outputs, and metadata."""

    points: FloatArray
    outputs: tuple[FloatArray, ...]
    metadata: object | None = None

    def __post_init__(self) -> None:
        """Retain real probe coordinates and normalized real callback columns."""
        object.__setattr__(self, "points", _as_real_array(self.points, name="points"))
        object.__setattr__(
            self, "outputs", tuple(_as_real_array(value, name="outputs") for value in self.outputs)
        )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class AffineCoefficients(ImmutableArrayRecord):
    """Coefficients for ``f(x) = linear @ x + constant``.

    Attributes
    ----------
    linear : FloatArray
        Linear coefficient vector.
    constant : FloatArray
        Constant offset in the coefficient model.
    """

    linear: FloatArray
    constant: FloatArray
    evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Require real coefficient data without changing shape or sentinel policy."""
        object.__setattr__(self, "linear", _as_real_array(self.linear, name="linear"))
        object.__setattr__(self, "constant", _as_real_array(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class QuadraticCoefficients(AffineCoefficients):
    """Coefficients for ``f(x) = x.T @ quadratic @ x + linear @ x + constant``.

    Attributes
    ----------
    quadratic : FloatArray
        Symmetric quadratic coefficient matrix.
    """

    quadratic: FloatArray

    def __post_init__(self) -> None:
        """Require real quadratic data alongside the affine coefficient terms."""
        object.__setattr__(self, "quadratic", _as_real_array(self.quadratic, name="quadratic"))
        AffineCoefficients.__post_init__(self)


@dataclass(frozen=True, slots=True)
class ProgramCoefficients(ImmutableArrayRecord):
    """Standard-form LP/QP coefficients.

    The objective is ``0.5 * x.T @ quadratic @ x + linear @ x + constant``;
    constraints are ``equality @ x == equality_bound`` and
    ``inequality @ x <= inequality_bound``.

    Attributes
    ----------
    quadratic : FloatArray | None
        Symmetric quadratic coefficient matrix.
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model.
    equality : FloatArray
        Equality values or coefficients; zero values are feasible.
    equality_bound : FloatArray
        Stored equality bound.
    inequality : FloatArray
        Inequality values or coefficients; nonpositive values are feasible.
    inequality_bound : FloatArray
        Stored inequality bound.
    """

    quadratic: FloatArray | None
    linear: FloatArray
    constant: float
    equality: FloatArray
    equality_bound: FloatArray
    inequality: FloatArray
    inequality_bound: FloatArray
    objective_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    inequality_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    equality_evaluation: CoefficientEvaluation | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Normalize real program coefficients before adapters consume them."""
        for name in (
            "quadratic",
            "linear",
            "equality",
            "equality_bound",
            "inequality",
            "inequality_bound",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _as_real_array(value, name=name))
        object.__setattr__(self, "constant", _as_real_scalar(self.constant, name="constant"))
        ImmutableArrayRecord.__post_init__(self)


def extract_affine_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
) -> AffineCoefficients | tuple[AffineCoefficients, ...]:
    """Recover exact affine coefficients from origin and unit-vector evaluations.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Scalar- or vector-valued callback to differentiate or evaluate.
    n_dimension : int
        Positive number of design variables.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional adapter used to evaluate callbacks at structured samples.

    Returns
    -------
    AffineCoefficients | tuple[AffineCoefficients, ...]
        Recovered coefficient model or models matching the callback outputs.

    """

    _validate_dimension(n_dimension)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return AffineCoefficients(np.empty((0, n_dimension)), np.empty(0))
    points = np.vstack((np.zeros((1, n_dimension)), np.eye(n_dimension)))
    outputs, evaluation = _evaluate_outputs_with_trace(function, points, evaluation_adapter)
    result = tuple(
        AffineCoefficients(
            (values[1:] - values[0]).T,
            values[0].copy(),
            evaluation=evaluation,
        )
        for values in outputs
    )
    return result[0] if len(result) == 1 else result


def extract_quadratic_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
) -> QuadraticCoefficients | tuple[QuadraticCoefficients, ...]:
    """Recover exact symmetric quadratic, linear, and constant coefficients.

    Parameters
    ----------
    function : BatchedFunction | Sequence[BatchedFunction] | None
        Scalar- or vector-valued callback to differentiate or evaluate.
    n_dimension : int
        Positive number of design variables.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Optional adapter used to evaluate callbacks at structured samples.

    Returns
    -------
    QuadraticCoefficients | tuple[QuadraticCoefficients, ...]
        Recovered coefficient model or models matching the callback outputs.

    """

    _validate_dimension(n_dimension)
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return QuadraticCoefficients(
            np.empty((0, n_dimension)),
            np.empty(0),
            np.empty((0, n_dimension, n_dimension)),
        )
    points: list[FloatArray] = [np.zeros(n_dimension)]
    for dimension in range(n_dimension):
        positive = np.zeros(n_dimension)
        positive[dimension] = 1.0
        points.extend((positive, -positive))
    pairs: list[tuple[int, int]] = []
    for first in range(n_dimension - 1):
        for second in range(first + 1, n_dimension):
            point = np.zeros(n_dimension)
            point[[first, second]] = 1.0
            points.append(point)
            pairs.append((first, second))
    evaluation_points = np.asarray(points)
    outputs, evaluation = _evaluate_outputs_with_trace(
        function,
        evaluation_points,
        evaluation_adapter,
    )
    result = tuple(
        _quadratic_coefficients_from_values(values, n_dimension, pairs, evaluation)
        for values in outputs
    )
    return result[0] if len(result) == 1 else result


def _quadratic_coefficients_from_values(
    values: FloatArray,
    n_dimension: int,
    pairs: Sequence[tuple[int, int]],
    evaluation: CoefficientEvaluation | None = None,
) -> QuadraticCoefficients:
    """Recover a symmetric quadratic model from structured probe values."""
    n_output = values.shape[1]
    constant = values[0].copy()
    linear = np.empty((n_output, n_dimension), dtype=np.float64)
    quadratic = np.zeros((n_output, n_dimension, n_dimension), dtype=np.float64)
    cursor = 1
    positive_values = np.empty((n_dimension, n_output), dtype=np.float64)
    for dimension in range(n_dimension):
        positive, negative = values[cursor], values[cursor + 1]
        cursor += 2
        positive_values[dimension] = positive
        linear[:, dimension] = (positive - negative) / 2.0
        quadratic[:, dimension, dimension] = (positive + negative) / 2.0 - constant
    for first, second in pairs:
        cross_total = values[cursor] - positive_values[first] - positive_values[second] + constant
        cursor += 1
        quadratic[:, first, second] = cross_total / 2.0
        quadratic[:, second, first] = cross_total / 2.0
    return QuadraticCoefficients(linear, constant, quadratic, evaluation=evaluation)


def extract_program_coefficients(
    objective: BatchedFunction,
    inequality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    equality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    *,
    programming: str = "linear",
    evaluation_adapter: FunctionEvaluationAdapter | None = None,
    objective_evaluation_adapter: FunctionEvaluationAdapter | None = None,
    constraint_evaluation_adapter: FunctionEvaluationAdapter | None = None,
    validate: bool = True,
    tolerance: float = 1e-8,
) -> ProgramCoefficients:
    """Recover and validate standard-form linear or quadratic program data.

    This portable numeric route checks model consistency at finite samples; it
    does not certify polynomial degree or replace exact symbolic proof. It
    supports vector functions, function sequences, and injected evaluation
    adapters while rejecting expressions that do not match the requested
    affine/quadratic model at independent validation points.

    Parameters
    ----------
    objective : BatchedFunction
        Objective callback evaluated at sample-major points.
    inequality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Optional affine residual callback, sequence of callbacks, or vector-valued
        callback for inequalities of the form ``g(x) <= 0``. Each result row
        corresponds to one sample.
    equality_constraints : BatchedFunction | Sequence[BatchedFunction] | None
        Optional affine residual callback, sequence of callbacks, or vector-valued
        callback for equalities of the form ``h(x) == 0``. Each result row
        corresponds to one sample.
    n_dimension : int
        Positive number of design variables.
    programming : str
        ``"linear"`` to extract an affine objective or ``"quadratic"`` to
        recover a quadratic objective; constraints remain affine in both modes.
    evaluation_adapter : FunctionEvaluationAdapter | None
        Backward-compatible adapter used for every callback unless a
        route-specific adapter is supplied.
    objective_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter used only for objective probes and validation.
    constraint_evaluation_adapter : FunctionEvaluationAdapter | None
        Adapter used only for inequality/equality probes and validation.
    validate : bool
        Whether to compare the recovered model with the callbacks at three
        independent validation points.
    tolerance : float
        Nonnegative relative and absolute tolerance used by the validation
        comparisons.

    Returns
    -------
    ProgramCoefficients
        Recovered coefficient model or models matching the callback outputs.

    """

    _validate_dimension(n_dimension)
    mode = programming.casefold()
    if mode not in {"linear", "quadratic"}:
        raise ValueError("programming must be 'linear' or 'quadratic'")
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be nonnegative and finite")
    objective_adapter = (
        evaluation_adapter if objective_evaluation_adapter is None else objective_evaluation_adapter
    )
    constraint_adapter = (
        evaluation_adapter
        if constraint_evaluation_adapter is None
        else constraint_evaluation_adapter
    )
    if mode == "linear":
        objective_coefficients = extract_affine_coefficients(
            objective,
            n_dimension,
            evaluation_adapter=objective_adapter,
        )
        if isinstance(objective_coefficients, tuple):
            raise ValueError("objective must provide exactly one output group")
        if objective_coefficients.constant.size != 1:
            raise ValueError("objective must contain exactly one scalar column")
        quadratic: FloatArray | None = None
        linear = objective_coefficients.linear[0]
        constant = float(objective_coefficients.constant[0])
        objective_evaluation = objective_coefficients.evaluation
    else:
        objective_quadratic = extract_quadratic_coefficients(
            objective,
            n_dimension,
            evaluation_adapter=objective_adapter,
        )
        if isinstance(objective_quadratic, tuple):
            raise ValueError("objective must provide exactly one output group")
        if objective_quadratic.constant.size != 1:
            raise ValueError("objective must contain exactly one scalar column")
        quadratic = 2.0 * objective_quadratic.quadratic[0]
        linear = objective_quadratic.linear[0]
        constant = float(objective_quadratic.constant[0])
        objective_evaluation = objective_quadratic.evaluation
    inequality, inequality_constant, inequality_evaluation = _constraint_coefficients(
        inequality_constraints,
        n_dimension,
        constraint_adapter,
    )
    equality, equality_constant, equality_evaluation = _constraint_coefficients(
        equality_constraints,
        n_dimension,
        constraint_adapter,
    )
    result = ProgramCoefficients(
        quadratic,
        np.asarray(linear, dtype=np.float64),
        constant,
        equality,
        -equality_constant,
        inequality,
        -inequality_constant,
        objective_evaluation=objective_evaluation,
        inequality_evaluation=inequality_evaluation,
        equality_evaluation=equality_evaluation,
    )
    if validate:
        _validate_program_model(
            result,
            objective,
            inequality_constraints,
            equality_constraints,
            objective_adapter,
            constraint_adapter,
            tolerance,
        )
    return result


def _constraint_coefficients(
    function: BatchedFunction | Sequence[BatchedFunction] | None,
    n_dimension: int,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[FloatArray, FloatArray, CoefficientEvaluation | None]:
    """Extract and vertically stack coefficients from constraint callbacks."""
    if function is None or (isinstance(function, Sequence) and len(function) == 0):
        return np.empty((0, n_dimension)), np.empty(0), None
    coefficients = extract_affine_coefficients(
        function,
        n_dimension,
        evaluation_adapter=adapter,
    )
    if isinstance(coefficients, tuple):
        linear = np.vstack([entry.linear for entry in coefficients])
        constant = np.concatenate([entry.constant for entry in coefficients])
        return linear, constant, coefficients[0].evaluation
    return coefficients.linear, coefficients.constant, coefficients.evaluation


def _validate_program_model(
    coefficients: ProgramCoefficients,
    objective: BatchedFunction,
    inequality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    equality_constraints: BatchedFunction | Sequence[BatchedFunction] | None,
    objective_adapter: FunctionEvaluationAdapter | None,
    constraint_adapter: FunctionEvaluationAdapter | None,
    tolerance: float,
) -> None:
    """Check extracted coefficients against callback values at validation points."""
    n_dimension = coefficients.linear.size
    base = np.linspace(-0.73, 0.91, n_dimension)
    points = np.vstack((base, -0.41 * base + 0.19, 1.37 * base - 0.23))
    objective_values = _evaluate_outputs(objective, points, objective_adapter)
    if len(objective_values) != 1 or objective_values[0].shape[1] != 1:
        raise ValueError("objective must contain one scalar output")
    predicted = points @ coefficients.linear + coefficients.constant
    if coefficients.quadratic is not None:
        predicted += 0.5 * np.einsum(
            "ni,ij,nj->n",
            points,
            coefficients.quadratic,
            points,
        )
    if not np.allclose(objective_values[0][:, 0], predicted, rtol=tolerance, atol=tolerance):
        raise ValueError("objective is not of the requested polynomial degree")
    for function, matrix, bound, name in (
        (
            inequality_constraints,
            coefficients.inequality,
            coefficients.inequality_bound,
            "inequality constraint",
        ),
        (
            equality_constraints,
            coefficients.equality,
            coefficients.equality_bound,
            "equality constraint",
        ),
    ):
        if function is None or (isinstance(function, Sequence) and len(function) == 0):
            continue
        actual = np.column_stack(_evaluate_outputs(function, points, constraint_adapter))
        expected = points @ matrix.T - bound
        if actual.shape != expected.shape or not np.allclose(
            actual,
            expected,
            rtol=tolerance,
            atol=tolerance,
        ):
            raise ValueError(f"{name} is not affine")


def _evaluate_functions(function: BatchedFunction, points: FloatArray) -> FloatArray:
    """Evaluate callbacks through the optional evaluation adapter."""
    values = _as_real_array(function(points), name="function")
    if values.ndim == 1:
        values = values[:, None]
    result = as_samples(values, name="function values")
    if result.shape[0] != points.shape[0]:
        raise ValueError("function must return one row per evaluation point")
    return result


def _evaluate_outputs(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[FloatArray, ...]:
    """Coerce callback output to one row per sampled design point."""

    outputs, _ = _evaluate_outputs_with_trace(function, points, adapter)
    return outputs


def _evaluate_outputs_with_trace(
    function: BatchedFunction | Sequence[BatchedFunction],
    points: FloatArray,
    adapter: FunctionEvaluationAdapter | None,
) -> tuple[tuple[FloatArray, ...], CoefficientEvaluation]:
    """Evaluate callbacks while retaining structured probes and adapter metadata."""

    if isinstance(function, Sequence):
        if not function:
            raise ValueError("function sequence must be nonempty")
        values: list[FloatArray] = []
        metadata: list[object | None] = []
        for item in function:
            raw_item = item(points) if adapter is None else adapter(item, points)
            if isinstance(raw_item, FunctionEvaluation):
                metadata.append(raw_item.metadata)
                raw_item = raw_item.values
            else:
                metadata.append(None)
            values.append(_normalize_output(raw_item, points.shape[0]))
        outputs = (np.asarray(np.column_stack(values), dtype=np.float64),)
        evaluation = CoefficientEvaluation(points, outputs, tuple(metadata))
        return outputs, evaluation
    raw = function(points) if adapter is None else adapter(function, points)
    metadata_value: object | None = None
    if isinstance(raw, FunctionEvaluation):
        metadata_value = raw.metadata
        raw = raw.values
    raw_outputs = raw if isinstance(raw, tuple) else (raw,)
    results = tuple(_normalize_output(value, points.shape[0]) for value in raw_outputs)
    return results, CoefficientEvaluation(points, results, metadata_value)


def _normalize_output(value: object, number_points: int) -> FloatArray:
    """Normalize one callback output to an aligned sample-major matrix."""

    values = _as_real_array(value, name="output")
    if values.ndim == 1:
        values = values[:, None]
    result = as_samples(values, name="function values")
    if result.shape[0] != number_points:
        raise ValueError("function must return one row per evaluation point")
    return result


def _validate_dimension(value: int) -> None:
    """Validate and return the positive integer design-space dimension."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("n_dimension must be a positive integer")
