# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select active-learning candidates near response limits or within predicted regions.

The samplers use random pools, bounded line searches, or acquisition optimization.
Each regional sampler returns a ``CandidateSelection``: the selected design and the evidence
of how it was chosen.
Maximin selection prefers the candidate farthest from its nearest observed design.
A random pool of ``n`` candidates in ``d`` dimensions stores about ``8 * n * (4 * d + 8)``
bytes while it is ranked. Choose the candidate count with this cost in mind. Without an
explicit count, the random samplers use :func:`default_candidate_count`, and the two-ray
line-search samplers use that count divided by the predicted rows of one ray.

An acquisition function assigns each design a score for choosing the next expensive
evaluation.
A ray starts at a design and extends in one direction; a chord joins two endpoints of a
regional line segment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from designoptpy.core import DeficitConversionPolicy, measure_normalization_factor
from designoptpy.core.arrays import BoolArray, FloatArray, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.regions import region_limit_line_search, select_max_distance
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.acquisition import (
    _SCIPY_MINIMIZE_METHOD_NAMES,
    AcquisitionOptimizationResult,
    CandidateSelection,
    _batched_gradient_step,
    _forward_difference_rows,
    accepted_optimizer_designs,
)
from designoptpy.surrogate.active_learning import (
    gaussian_straddle_acquisition,
    uniform_design_box_sampler,
)
from designoptpy.surrogate.gaussian_process import GaussianProcessSurrogate
from designoptpy.surrogate.learning_boundaries import (
    BoxSamplingFunction,
    _draw_box_sample,
    _existing_rows,
    _first_occurrence_mask,
    _model_training_data,
    _validated_evaluation_ledger,
)
from designoptpy.surrogate.model_protocols import (
    Prediction,
    RetainedPredictionModel,
    _acquisition_prediction,
    _real_numeric_array,
    _selected_mean,
    validate_prediction_batch,
)

type ScalarAcquisition = Callable[[FloatArray], FloatArray]
type ConstraintFunction = Callable[[FloatArray], FloatArray]

# SciPy ``minimize`` methods that honor general inequality constraints. Other methods
# ignore them with only a warning.
_CONSTRAINED_SCIPY_METHODS = frozenset({"slsqp", "trust-constr", "cobyla", "cobyqa"})


class LimitAcquisition(Protocol):
    """Evaluate a limit acquisition with built-in keyword options.

    An acquisition function assigns a score for choosing a new design near response
    limits.
    A Python Protocol specifies its call interface without requiring inheritance.
    Matching this interface by available methods is structural typing.
    """

    def __call__(
        self,
        prediction: Prediction,
        lower_limits: FloatArray,
        upper_limits: FloatArray,
        exploration_factor: float,
        **options: object,
    ) -> FloatArray:
        """Score each prediction for a response-limit evaluation.

        Parameters
        ----------
        prediction : Prediction
            Sample-major means and available predictive uncertainty.
        lower_limits, upper_limits : ndarray
            Inclusive response bounds for each output.
        exploration_factor : float
            Weight controlling uncertainty-driven exploration.
        **options : object
            Named acquisition settings.

        Returns
        -------
        ndarray of shape (n_samples,)
            One gain per predicted design. Acquisition scores rank designs for evaluation.
        """
        ...


class InitialPointSelector(Protocol):
    """Select training-row indices, with replacement when desired."""

    def __call__(
        self,
        number_available: int,
        number_selected: int,
        rng: np.random.Generator,
        **options: object,
    ) -> IntArray:
        """Select existing training-row indices for line-search starts.

        Parameters
        ----------
        number_available, number_selected : int
            Available training rows and requested starts.
        rng : numpy.random.Generator
            Random source controlling selection.
        **options : object
            Named selection settings, including any replacement policy.

        Returns
        -------
        ndarray of int, shape (number_selected,)
            Selected indices. Replacement permits more starts than distinct training rows.
        """
        ...


class DirectionSamplingFunction(Protocol):
    """Generate line-search directions."""

    def __call__(
        self,
        number_directions: int,
        dimension: int,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray:
        """Generate direction rows for bounded line searches.

        Parameters
        ----------
        number_directions, dimension : int
            Requested direction rows and components per row.
        rng : numpy.random.Generator
            Random source controlling direction generation.
        **options : object
            Named sampling settings.

        Returns
        -------
        ndarray of shape (number_directions, dimension)
            Finite nonzero rays. A ray extends a starting design in one direction.
        """
        ...


class InternalAcquisitionOptimizer(Protocol):
    """Optimize one acquisition start with an optional <=0 constraint.

    Acquisition scores rank designs for their next expensive evaluation.
    A constraint residual at or below zero indicates that the candidate satisfies the
    constraint.
    A Python Protocol specifies the required call interface without requiring
    inheritance. Matching it by available methods is structural typing.
    """

    def __call__(
        self,
        acquisition: ScalarAcquisition,
        design_space: Box,
        initial_design: FloatArray,
        constraint: ConstraintFunction | None,
        rng: np.random.Generator,
        **options: object,
    ) -> AcquisitionOptimizationResult | tuple[FloatArray, float]:
        """Refine one acquisition start under optional predicted constraints.

        Parameters
        ----------
        acquisition : callable
            Sample-major gain callback to maximize.
        design_space : Box
            Finite coordinate bounds.
        initial_design : ndarray of shape (n_dimensions,)
            Starting coordinate row.
        constraint : callable or None
            Residual callback. Nonpositive residuals indicate feasible designs.
        rng : numpy.random.Generator
            Random source controlling stochastic searches.
        **options : object
            Named optimizer settings.

        Returns
        -------
        AcquisitionOptimizationResult or tuple
            Candidate and negative acquisition objective, with optional convergence data.
            Negating a gain turns maximization into minimization.
        """
        ...


def random_initial_point_selector(
    number_available: int,
    number_selected: int,
    rng: np.random.Generator,
    **options: object,
) -> IntArray:
    """Select candidate indices uniformly at random.

    Parameters
    ----------
    number_available : int
        Number of candidate indices in the selection pool.
    number_selected : int
        Number of indices to draw.
    rng : numpy.random.Generator
        Generator controlling the random draw.
    **options : object
        Supports Boolean ``replace``; replacement defaults to true.

    Returns
    -------
    ndarray of int, shape (number_selected,)
        Selected zero-based indices in ``[0, number_available)``, potentially repeated.

    Raises
    ------
    TypeError
        If ``replace`` is not Boolean or another option is supplied.
    ValueError
        If NumPy rejects the counts, for example more selections than available indices
        without replacement.

    Notes
    -----
    Zero-based indexing starts at zero. Sampling with replacement permits the same index
    to appear more than once.
    """

    replace = options.pop("replace", True)
    if not isinstance(replace, bool):
        raise TypeError("replace must be boolean")
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"random_initial_point_selector got unsupported options: {names}")
    return np.asarray(
        rng.choice(number_available, size=number_selected, replace=replace),
        dtype=np.int64,
    )


def uniform_direction_sampler(
    number_directions: int,
    dimension: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw direction components independently from a uniform interval.

    Parameters
    ----------
    number_directions : int
        Number of direction rows to generate.
    dimension : int
        Number of components per direction.
    rng : numpy.random.Generator
        Generator controlling the draw.
    **options : object
        Optional finite scalar ``lower`` and ``upper`` interval endpoints;
        defaults are -1 and 1.

    Returns
    -------
    ndarray of shape (number_directions, dimension)
        Unnormalized sampled directions with components in ``[lower, upper)``.

    Raises
    ------
    TypeError
        If an endpoint is not a real number or another option is supplied.
    ValueError
        If the endpoints are not finite or ``lower >= upper``.
    """

    lower_value = options.pop("lower", -1.0)
    upper_value = options.pop("upper", 1.0)
    numeric_types = (int, float, np.integer, np.floating)
    if (
        isinstance(lower_value, bool)
        or not isinstance(lower_value, numeric_types)
        or isinstance(upper_value, bool)
        or not isinstance(upper_value, numeric_types)
    ):
        raise TypeError("direction bounds must be numeric")
    lower = float(lower_value)
    upper = float(upper_value)
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"uniform_direction_sampler got unsupported options: {names}")
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("direction bounds must be finite and increasing")
    return rng.uniform(lower, upper, size=(number_directions, dimension))


def scipy_internal_acquisition_optimizer(
    acquisition: ScalarAcquisition,
    design_space: Box,
    initial_design: FloatArray,
    constraint: ConstraintFunction | None,
    rng: np.random.Generator,
    **options: object,
) -> AcquisitionOptimizationResult:
    """Optimize a scalar acquisition within box and optional constraints.

    DesignOptRs uses a native algorithm in this role: bounded coordinate pattern search,
    ``native_internal_acquisition_optimizer`` of ``designopt-surrogate``, the default of its
    optimal-acquisition samplers.

    Parameters
    ----------
    acquisition : callable
        Sample-major (one row per sample) acquisition to maximize.
    design_space : Box
        Finite lower and upper design bounds.
    initial_design : ndarray of shape (n_dimensions,)
        Starting point for SciPy's local optimizer.
    constraint : callable, optional
        Sample-major residual constrained to be nonpositive.
    rng : numpy.random.Generator
        Accepted for optimizer protocol compatibility; this implementation is deterministic
        (reproducible for the same inputs).
    **options : object
        Optional SciPy ``method`` (default ``"SLSQP"``), ``tol``, and nested ``options``
        mapping. With a constraint, the method must be SLSQP, trust-constr, COBYLA, or
        COBYQA. The Boolean ``batched_gradient`` (default False) makes one acquisition
        call give each forward-difference gradient and one constraint call give each
        constraint Jacobian (see Notes); the method must then be SLSQP or L-BFGS-B.

    Returns
    -------
    AcquisitionOptimizationResult
        Useful bounded coordinates and negative acquisition with independent
        convergence/status and actual query/iteration work. ``optimizer_iterations`` is
        None and ``status_codes`` is empty when SciPy reports no iteration count or
        status, for example on a fixed box whose lower and upper bounds are equal.
        A finite endpoint outside the box is returned as its nearest box point, with the
        negative acquisition of that point (see Notes).

    Raises
    ------
    ValueError
        If the start is invalid, or if a constraint is given with a method that ignores
        constraints. The method check runs before any acquisition call. Also if SciPy
        returns coordinates that are not finite or a nonfinite objective. Also if
        ``batched_gradient`` is True with a method other than SLSQP or L-BFGS-B, or with
        an ``eps`` step that does not fit the design dimension.
    TypeError
        If an option is unsupported or has the wrong type.

    Notes
    -----
    Acquisition is a score maximized to choose the next evaluation. Negating it allows
    use of a minimization algorithm.
    A callable is a function or object supporting a function call. Convergence means the
    optimizer met its numerical convergence criteria. An iteration limit alone does
    not establish convergence.
    SciPy ignores a constraint with a method such as L-BFGS-B and only warns. The
    optimizer could then return a design outside the predicted region while the caller
    believes the constraint held, so this function rejects that configuration first.
    On a fixed box SciPy skips the optimization and omits the iteration count and the
    status. The result reports them as unavailable instead of failing.

    Each call is one plain bounded local solve from the given start. No feasibility
    repair runs before it, and no best-feasible point replaces its endpoint. A
    replacement point would carry the convergence evidence of another point. The callers
    keep robustness through several independent trial starts, and the exploration sampler
    applies a region check and a fallback after optimization.

    A failed constrained solve can stop outside the bounds. For example, COBYLA maximizing
    ``x`` on ``[0, 1]`` under ``2 - x <= 0`` returns ``x = 1.5`` with ``success=False``.
    Every caller proposes designs inside the box only. The function therefore clips each
    coordinate of a finite endpoint to its bounds; for a box, this gives the nearest box
    point (the Euclidean projection). It then evaluates the acquisition again at that
    point, so the objective describes the returned design. The convergence flag and the
    status still describe the solve, so a failed solve stays a nonconverged candidate.
    ``predictor_rows`` counts actual objective queries and includes this extra query.

    Without gradient functions, SciPy estimates the objective gradient and the constraint
    Jacobian by forward differences. Each estimate calls the function once per moved
    coordinate, each time on one row, and every call pays the fixed cost of one model
    prediction. With ``batched_gradient=True``, the optimizer builds the point and its
    moved rows with SciPy's step rule (the absolute step ``eps`` of the method and the
    same bound handling; see :func:`scipy_uncertainty_optimizer`). One acquisition call on
    these rows gives the gradient, and one constraint call gives the constraint Jacobian.
    SLSQP asks for values alone in its line search; these requests keep the one-row
    objective. L-BFGS-B asks for the value and the gradient together, so one call gives
    both (``jac=True``). ``predictor_rows`` counts every acquisition row. In a
    measurement with a fitted Gaussian process (80 training rows, 6 design variables, 10
    starts with SLSQP), the option reduced the time of
    :func:`sample_limit_optimal_acquisition` from 0.59 s to 0.26 s and of
    :func:`sample_exploration_optimal_acquisition` from 0.57 s to 0.22 s.

    The option is off by default because it can change results in the last digits: a
    batched prediction can round differently from a one-row prediction, and a difference
    quotient amplifies that rounding. The design, the iteration count, and a marginal
    convergence flag can then differ. SciPy removes a fixed coordinate (equal bounds) only
    when it differentiates itself; with the option, the coordinate stays in the problem
    with derivative zero, so the iterates can differ within the solver tolerance.
    """

    del rng
    initial_design = _real_numeric_array(initial_design, "initial_design")
    if initial_design.shape != (design_space.dimension,) or not np.all(
        design_space.classify(initial_design[None, :])[0]
    ):
        raise ValueError("initial_design must be a finite in-bounds design vector")
    predictor_rows = 0

    def objective(point: FloatArray) -> float:
        """Negate the acquisition for SciPy minimization.

        Parameters
        ----------
        point : ndarray of shape (n_dimensions,)
            Candidate design.

        Returns
        -------
        float
            Negative scalar acquisition at the candidate.

        Raises
        ------
        ValueError
            If the acquisition does not return one finite value.
        """
        nonlocal predictor_rows
        predictor_rows += 1
        value = _real_numeric_array(acquisition(point[None, :]), "acquisition")
        if value.size != 1 or not np.all(np.isfinite(value)):
            raise ValueError("acquisition must return one finite value per candidate")
        return -float(value.reshape(-1)[0])

    method = parse_choice(
        options.pop("method", "SLSQP"), _SCIPY_MINIMIZE_METHOD_NAMES, name="optimizer method"
    )
    tolerance = options.pop("tol", None)
    minimize_options = options.pop("options", None)
    batched_gradient = options.pop("batched_gradient", False)
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"scipy_internal_acquisition_optimizer got unsupported options: {names}")
    if tolerance is not None and not isinstance(tolerance, (int, float)):
        raise TypeError("optimizer option 'tol' must be numeric")
    if minimize_options is not None and not isinstance(minimize_options, Mapping):
        raise TypeError("optimizer option 'options' must be a mapping")
    if not isinstance(batched_gradient, bool):
        raise TypeError("optimizer option 'batched_gradient' must be bool")
    if constraint is not None and method.casefold() not in _CONSTRAINED_SCIPY_METHODS:
        raise ValueError(
            f"method {method!r} ignores constraints; use SLSQP, trust-constr, COBYLA, or COBYQA"
        )
    step = (
        _batched_gradient_step(method, minimize_options, design_space.dimension)
        if batched_gradient
        else None
    )

    def objective_and_gradient(point: FloatArray) -> tuple[float, FloatArray]:
        """Negate the acquisition and its forward-difference gradient in one call.

        Parameters
        ----------
        point : ndarray of shape (n_dimensions,)
            Candidate design.

        Returns
        -------
        value : float
            Negative scalar acquisition at the candidate.
        gradient : ndarray of shape (n_dimensions,)
            Forward-difference gradient of the negative acquisition. A fixed coordinate
            has derivative zero.

        Raises
        ------
        ValueError
            If the acquisition does not return one finite value per row.
        """
        nonlocal predictor_rows
        assert step is not None  # Built only when the batched gradient is on.
        rows, free, steps = _forward_difference_rows(point, design_space, step)
        predictor_rows += rows.shape[0]
        values = -_real_numeric_array(acquisition(rows), "acquisition").reshape(-1)
        if values.shape != (rows.shape[0],) or not np.all(np.isfinite(values)):
            raise ValueError("acquisition must return one finite value per candidate")
        gradient = np.zeros(design_space.dimension)
        gradient[free] = (values[1:] - values[0]) / steps
        return float(values[0]), gradient

    constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:
        selected_constraint = constraint

        def constraint_jacobian(point: FloatArray) -> FloatArray:
            """Return the forward-difference Jacobian of the negated constraint in one call.

            Parameters
            ----------
            point : ndarray of shape (n_dimensions,)
                Candidate design.

            Returns
            -------
            ndarray of shape (n_constraints, n_dimensions)
                Derivatives of the SciPy residual ``-constraint``. A fixed coordinate has
                derivative zero.
            """
            assert step is not None  # Built only when the batched gradient is on.
            rows, free, steps = _forward_difference_rows(point, design_space, step)
            values = -_real_numeric_array(selected_constraint(rows), "constraint")
            values = values.reshape(rows.shape[0], -1)
            jacobian = np.zeros((values.shape[1], design_space.dimension))
            jacobian[:, free] = ((values[1:] - values[0]) / steps[:, None]).T
            return jacobian

        residual: dict[str, object] = {
            "type": "ineq",
            "fun": lambda point: (
                -_real_numeric_array(
                    selected_constraint(np.asarray(point, dtype=float)[None, :]), "constraint"
                ).reshape(-1)
            ),
        }
        if step is not None:
            residual["jac"] = constraint_jacobian
        constraints = (residual,)
    # L-BFGS-B always asks for the value and the gradient together, so one call serves
    # both (jac=True). SLSQP also asks for values alone in its line search; these keep the
    # one-row objective, and only its gradient requests use the batched rows.
    function: Callable[[FloatArray], float | tuple[float, FloatArray]] = objective
    gradient_function: Callable[[FloatArray], FloatArray] | bool | None = None
    if step is not None and method.casefold() == "l-bfgs-b":
        function, gradient_function = objective_and_gradient, True
    elif step is not None:
        gradient_function = lambda point: objective_and_gradient(point)[1]  # noqa: E731
    result = minimize(
        function,
        initial_design,
        method=method,
        jac=gradient_function,
        bounds=list(zip(design_space.lower, design_space.upper, strict=True)),
        constraints=constraints,
        tol=None if tolerance is None else float(tolerance),
        options=None if minimize_options is None else dict(minimize_options),
    )
    point = _real_numeric_array(result.x, "x")
    if point.shape != initial_design.shape or not np.all(np.isfinite(point)):
        raise ValueError("optimizer returned invalid design coordinates")
    objective_value = float(result.fun)
    # Box projection: a finite endpoint outside the bounds moves to the nearest box point,
    # and its acquisition is evaluated again. The convergence evidence still describes the solve.
    projected = np.clip(point, design_space.lower, design_space.upper)
    if np.any(projected != point):
        point = projected
        objective_value = objective(point)
    if not np.isfinite(objective_value):
        raise ValueError("optimizer returned a nonfinite objective")
    # A fixed box has no free coordinate; SciPy then omits ``nit`` and ``status``.
    iterations = getattr(result, "nit", None)
    status = getattr(result, "status", None)
    return AcquisitionOptimizationResult(
        point[None, :],
        np.array([objective_value]),
        bool(result.success),
        "converged" if result.success else "nonconvergence",
        predictor_rows,
        None if iterations is None else int(iterations),
        () if status is None else (int(status),),
    )


def default_candidate_count(n_dimensions: int) -> int:
    """Return the default size of a random candidate pool.

    Parameters
    ----------
    n_dimensions : int
        Positive number of design variables ``d``.

    Returns
    -------
    int
        ``min(1_000_000, floor(53_687_091 / (3 * d + 8)))`` candidate rows. Up to 15
        design variables this is 1,000,000; for example, 20 design variables give 789,516.

    Raises
    ------
    TypeError
        If ``n_dimensions`` is not an integer.
    ValueError
        If ``n_dimensions`` is below one, or the rule gives no candidate (more than about
        17.9 million design variables).

    Notes
    -----
    The random samplers use this count when their candidate count is omitted. A larger
    pool resolves the predicted response boundary more finely. Its prediction work and
    memory grow in proportion to the count, so this default is a thorough, not a cheap,
    search. The two-ray samplers divide this count by the largest number of predicted rows
    of one ray (85 for ``sample_limit_line_search`` and 84 for
    ``sample_exploration_line_search`` at the default 20 line-search iterations), so a
    default call has the prediction budget of one default random pool.

    The rule estimates ``3 * d + 8`` doubles of storage per candidate;
    ``53_687_091`` doubles are 80 percent of 512 MiB. The Python samplers store about
    ``4 * d + 8`` doubles per candidate while they rank the pool. A default Python pool
    can therefore use up to one third more memory than that estimate, about 546 MiB at
    most. Neither estimate includes model or callback workspace. The count is a default,
    not a cap: an explicit count can be larger.
    """
    dimension = validate_integer(n_dimensions, "n_dimensions", minimum=1)
    count = min(1_000_000, 53_687_091 // (3 * dimension + 8))
    if count < 1:
        raise ValueError(f"the default candidate rule gives no candidate for {dimension} variables")
    return count


# Largest number of predicted rows of one ray of a two-ray sampler at the default
# max_line_search_iterations=20: one prediction of its start, 21 first-search probes and
# 20 bisection probes in each of the two directions, and the final predictions (the two
# endpoints of the limit search, or the one chord point of the exploration search).
_LIMIT_LINE_SEARCH_ROWS_PER_RAY = 1 + 2 * (21 + 20) + 2
_EXPLORATION_LINE_SEARCH_ROWS_PER_RAY = 1 + 2 * (21 + 20) + 1


def _candidate_count(parameters: object, n_dimensions: int, rows_per_candidate: int = 1) -> int:
    """Resolve the requested positive number of candidate designs from acquisition options.

    Parameters
    ----------
    parameters : int, mapping, or None
        Candidate count, or options containing ``NumberOfCandidates`` or
        ``number_of_candidates``. None, or a mapping whose count is None, selects the
        default count ``max(1, default_candidate_count(d) // rows_per_candidate)``.
    n_dimensions : int
        Positive design dimension used by the default count.
    rows_per_candidate : int, default=1
        Largest number of predicted rows of one candidate at the default settings. A
        random pool predicts one row per candidate; a ray of a two-ray sampler predicts
        many. The default count then has the prediction budget of one default random pool.

    Returns
    -------
    int
        Positive candidate count.

    Raises
    ------
    ValueError
        If a mapping has no candidate count, or the count is below one.
    TypeError
        If the count is not an integer.
    """
    value = parameters
    if isinstance(parameters, Mapping):
        for name in ("NumberOfCandidates", "number_of_candidates"):
            if name in parameters:
                value = parameters[name]
                break
        else:
            raise ValueError("acquisition_parameters must contain NumberOfCandidates")
    if value is None:
        return max(1, default_candidate_count(n_dimensions) // rows_per_candidate)
    return validate_integer(value, "NumberOfCandidates", minimum=1)


def _exploration_factor(parameters: object) -> float:
    """Extract a nonnegative uncertainty-expansion factor, including positive infinity.

    Parameters
    ----------
    parameters : real scalar, mapping, or None
        Factor, or options containing ``ExplorationFactor`` or ``exploration_factor``.
        None selects the default factor 0.5.

    Returns
    -------
    float
        Nonnegative factor. Positive infinity selects pure uncertainty acquisition.

    Raises
    ------
    ValueError
        If the option is missing, Boolean, negative, nonnumeric, or NaN.

    Notes
    -----
    Finite factors expand a predicted mean by its uncertainty before ranking candidates.
    Infinity requests uncertainty alone, avoiding multiplication by an infinite factor.
    The default 0.5 weights the predictive deviation by one half against the distance to
    the nearer response boundary.
    """
    if parameters is None:
        return 0.5
    value = parameters
    if isinstance(parameters, Mapping):
        for name in ("ExplorationFactor", "exploration_factor"):
            if name in parameters:
                value = parameters[name]
                break
        else:
            raise ValueError("acquisition_parameters must contain ExplorationFactor")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("ExplorationFactor must be a nonnegative scalar or infinity")
    factor = float(value)
    if factor < 0 or np.isnan(factor):
        raise ValueError("ExplorationFactor must be a nonnegative scalar or infinity")
    return factor


def _limit(value: ArrayLike | None, measure_index: int, default: float) -> float:
    """Return a scalar limit for one selected response output.

    Parameters
    ----------
    value : real scalar, array_like, or None
        Shared scalar limit or one limit per output. ``None`` selects ``default``.
    measure_index : int
        Zero-based output index when ``value`` contains several limits.
    default : float
        Limit used when the caller supplies no value.

    Returns
    -------
    float
        Selected lower or upper limit. Infinite limits can leave one side unbounded.

    Raises
    ------
    ValueError
        If supplied values are not real, contain NaN at the selected output, or do not
        contain the requested output.

    Notes
    -----
    A scalar applies to any selected output; a vector retains output-specific limits.
    This selection keeps acquisition comparisons in the selected response's units.
    """
    if value is None:
        return default
    array = _real_numeric_array(value, "measure limits").reshape(-1)
    if array.size == 1:
        result = float(array[0])
    elif 0 <= measure_index < array.size:
        result = float(array[measure_index])
    else:
        raise ValueError("measure limit does not contain the requested measure")
    if np.isnan(result):
        raise ValueError("measure limits must not contain NaN")
    return result


def _training(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
) -> tuple[FloatArray, FloatArray]:
    """Read the retained training designs and one response column for a sampling request.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with readable training data.
    design_space : Box
        Proposal box. Its dimension must match the training designs.
    measure_index : int
        Zero-based response column.

    Returns
    -------
    designs : ndarray of shape (n_samples, design_space.dimension)
        Independent copy of the finite training designs.
    responses : ndarray of shape (n_samples,)
        The selected finite response column.

    Raises
    ------
    TypeError
        If ``measure_index`` is not an integer.
    ValueError
        If ``measure_index`` is negative, the model lacks finite aligned training data,
        or the data do not match the proposal width or the requested output.
    """
    measure_index = validate_integer(measure_index, "measure_index", minimum=0)
    x, y = _model_training_data(model, "model")
    if x.shape[1] != design_space.dimension or measure_index >= y.shape[1]:
        raise ValueError("model training data are incompatible with the sampling request")
    return x, y[:, measure_index]


def _predict_measure(model: RetainedPredictionModel, designs: FloatArray, index: int) -> FloatArray:
    """Return one selected column of predicted mean responses.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model.
    designs : ndarray of shape (n_samples, n_dimensions)
        Query designs.
    index : int
        Nonnegative zero-based output column.

    Returns
    -------
    ndarray of shape (n_samples,)
        Finite predicted means of the selected output.

    Raises
    ------
    ValueError
        If the prediction is not one finite row per design, or a selected-output
        capability does not return exactly one column.
    IndexError
        If the model has no output ``index``. The samplers check ``index`` against the
        training responses first, so a consistent model does not raise it.

    Notes
    -----
    A model that provides ``predict_mean(designs, index)`` skips its uncertainty step and
    the other outputs. Otherwise a model that provides ``predict_selected(designs, index)``
    computes only the requested output, as in ``predict_measures``. Other models predict
    every output, and the function keeps the requested column. Each capability must give
    the same means as ``predict``.
    """
    return _selected_mean(model, designs, index)


def _grown_training_box(points: FloatArray, design_space: Box, growth_rate: float) -> Box:
    """Project training-region bounds into the proposal box before configured growth.

    Parameters
    ----------
    points : ndarray of shape (n_points, n_dimensions)
        Training designs. They can lie outside ``design_space``.
    design_space : Box
        Proposal box.
    growth_rate : float
        Nonnegative finite growth fraction passed to :meth:`Box.grown`.

    Returns
    -------
    Box
        The bounding box of ``points``, clipped to ``design_space`` and then grown
        within it.

    Raises
    ------
    ValueError
        If ``growth_rate`` is negative or not finite.

    Notes
    -----
    Historical rows stay unchanged. Projecting bounds permits a narrower proposal domain
    while the regional candidate box remains valid for bounded growth.
    """
    if not np.isfinite(growth_rate) or growth_rate < 0:
        raise ValueError("region_growth_rate must be nonnegative and finite")
    lower = np.clip(np.min(points, axis=0), design_space.lower, design_space.upper)
    upper = np.clip(np.max(points, axis=0), design_space.lower, design_space.upper)
    return Box(lower, upper).grown(design_space, growth_rate)


def _region_membership_and_margin(
    measure: FloatArray,
    lower_limit: float | None,
    upper_limit: float | None,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return regional membership and signed margins for predicted response values.

    Parameters
    ----------
    measure : ndarray
        Selected predicted response values.
    lower_limit, upper_limit : float or None
        Requested region limits. At least one must be present.

    Returns
    -------
    ndarray of bool
        Inclusive membership between two limits. With only an upper limit, members are
        the values strictly above it. With only a lower limit, members are the values
        below it.
    ndarray
        Positive interior distance, zero at the boundary, and negative exterior distance.
        Distances have the same units and shape as ``measure``.

    Raises
    ------
    ValueError
        If both limits are missing or the lower limit exceeds the upper limit.

    Notes
    -----
    This function is the one region-membership rule of the package. The random and
    line-search exploration samplers and ``top_down.ExplorationCandidateStrategy`` all
    call it:

    - both limits: the closed interval ``lower <= y <= upper``;
    - only an upper limit: the open exterior ``y > upper``;
    - only a lower limit: the open exterior ``y < lower``.

    Two limits define the acceptable interval, so its boundary belongs to it. One limit
    asks for the rejected side of that boundary, so the boundary itself is excluded.
    The nearer boundary sets the signed margin.

    ``sample_exploration_optimal_acquisition`` also applies this rule to its optimized
    designs. Its optimizer works with the closed condition ``r(x) <= 0``, because a
    constrained optimum need not exist on an open set. The reported membership and the
    ranking use this rule.
    """
    if lower_limit is None and upper_limit is None:
        raise ValueError("an exploration region requires at least one limit")
    if lower_limit is None:
        assert upper_limit is not None
        return measure > upper_limit, measure - upper_limit
    if upper_limit is None:
        return measure < lower_limit, lower_limit - measure
    if lower_limit > upper_limit:
        raise ValueError("lower_limit must not exceed upper_limit")
    return (
        (measure >= lower_limit) & (measure <= upper_limit),
        np.minimum(measure - lower_limit, upper_limit - measure),
    )


def _margin_to_limits(measure: FloatArray, lower: float, upper: float) -> FloatArray:
    """Return dimensionless distances to the nearer requirement limit.

    Parameters
    ----------
    measure : ndarray of shape (n_candidates,)
        Selected predicted response values.
    lower, upper : float
        Requirement limits. Infinity leaves a requirement side unbounded.

    Returns
    -------
    ndarray of shape (n_candidates,)
        Nonnegative distances divided by the common response normalization factor.

    Notes
    -----
    ``measure_normalization_factor`` supplies one common divisor for the selected response.
    The divisor first uses a positive finite limit span.
    If that scale is unusable, it tries the absolute upper limit, then the absolute lower
    limit, then one.
    This call leaves observation-based normalization disabled.
    A common divisor lets cutoff tolerances compare candidate proximity without units.
    The nearer limit controls the distance because either boundary can change feasibility.
    """
    factor = float(measure_normalization_factor(measure[:, None], lower, upper)[0])
    return np.minimum(np.abs(lower - measure) / factor, np.abs(measure - upper) / factor)


def _cutoff(margin: FloatArray, minimum: float, maximum: float) -> NDArray[np.bool_]:
    """Select finite nonnegative margins within an expanding cutoff.

    Parameters
    ----------
    margin : ndarray
        Candidate margins in the same normalized units as the cutoffs.
    minimum, maximum : float
        Positive finite cutoff bounds, ordered from smaller to larger.

    Returns
    -------
    ndarray of bool
        Selection mask with the shape of ``margin`` and at least one selected entry.
        If no margin meets the maximum cutoff, the mask selects the smallest valid
        margin.

    Raises
    ------
    ValueError
        If cutoff bounds are invalid or no finite nonnegative margin exists.

    Notes
    -----
    The function begins at the minimum cutoff and increases it tenfold until a candidate
    qualifies. It stops at the maximum cutoff. The nearest valid candidate supplies a
    final fallback. This preserves a useful proposal when a sampled pool misses a narrow
    boundary region.
    """
    if not np.isfinite(minimum) or minimum <= 0 or not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("cutoff tolerances must be positive and finite")
    if minimum > maximum:
        raise ValueError("minimum_tolerance_cutoff cannot exceed maximum_tolerance_cutoff")
    valid = np.isfinite(margin) & (margin >= 0)
    if not np.any(valid):
        raise ValueError("no candidate has a finite nonnegative prediction margin")
    tolerance = minimum
    selected = valid & (margin <= tolerance)
    while not np.any(selected) and tolerance < maximum:
        tolerance = min(10 * tolerance, maximum)
        selected = valid & (margin <= tolerance)
    if not np.any(selected):
        valid_indices = np.flatnonzero(valid)
        selected[valid_indices[int(np.argmin(margin[valid]))]] = True
    return selected


def _excluded_rows(
    evaluation_ledger: FloatArray | None,
    design_space: Box,
    allow_repeated_evaluations: bool,
) -> FloatArray | None:
    """Return the known rows that a sampler must not propose, or None when repeats are allowed.

    Parameters
    ----------
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates, including rows outside a narrowed box.
    design_space : Box
        Proposal domain; supplies the ledger coordinate width.
    allow_repeated_evaluations : bool
        True keeps the standalone sampler's repeated-design behavior.

    Returns
    -------
    ndarray or None
        Validated known rows when repeats are disabled. Otherwise None.

    Raises
    ------
    ValueError
        If the repetition control is not Boolean or the ledger is malformed.
    """
    if not isinstance(allow_repeated_evaluations, bool):
        raise ValueError("allow_repeated_evaluations must be bool")
    if allow_repeated_evaluations:
        return None
    return _validated_evaluation_ledger(evaluation_ledger, design_space)


def _novel(designs: FloatArray, known: FloatArray | None) -> NDArray[np.bool_]:
    """Mark the first occurrence of each row that is absent from ``known``, by exact coordinates.

    A repeated row inside ``designs`` would spend a second expensive evaluation on one design, as
    a row in ``known`` would. The mask therefore keeps only the first occurrence and the proposal
    order. Exact equality defines a repeat, because a distance tolerance could suppress real
    changes.

    Parameters
    ----------
    designs : ndarray of shape (n_designs, n_dimensions)
        Proposed designs.
    known : ndarray of shape (n_known, n_dimensions) or None
        Rows to exclude. None means repeats are allowed, also inside ``designs``.

    Returns
    -------
    ndarray of bool, shape (n_designs,)
        True for each first occurrence of a row not in ``known``. With ``known=None``, every
        row is True.
    """
    if known is None:
        return np.ones(designs.shape[0], dtype=bool)
    novel = _first_occurrence_mask(designs)
    novel[novel] = ~_existing_rows(designs[novel], known)
    return novel


def sample_limit_random(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    region_growth_rate: float = 0.1,
    minimum_tolerance_cutoff: float = 1e-6,
    maximum_tolerance_cutoff: float = 1e-1,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Sample a maximin design near either requested measure limit.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model containing compatible training data.
    design_space : Box
        Bounds for candidate designs.
    measure_index : int
        Zero-based predicted output column.
    lower_limit, upper_limit : array_like or None
        Scalar or per-measure interval bounds; omitted sides are unbounded.
    acquisition_parameters : int, mapping, or None, default=None
        Positive candidate count or mapping containing ``NumberOfCandidates``. None
        selects :func:`default_candidate_count` of the design dimension.
    sampling_function : callable
        Candidate sampler receiving a box, count, and generator.
    sampling_options : mapping, optional
        Options forwarded to ``sampling_function``.
    region_growth_rate : float
        Nonnegative growth applied to the training-data bounding box.
    minimum_tolerance_cutoff, maximum_tolerance_cutoff : float
        Positive dimensionless thresholds for normalized distance to the response boundary.
        Defaults are 1e-6 and 1e-1. The maximum limits threshold expansion.
        If no candidate meets it, the nearest valid candidate remains available.
    distance_metric : str
        Metric used for maximin selection from training designs.
    distance_options : mapping, optional
        Options forwarded to the distance calculation.
    rng : numpy.random.Generator | int | None
        Generator controlling candidate sampling.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the candidate farthest from retained
        training points among those passing the adaptive cutoff. If none meets the maximum
        cutoff, the valid candidate nearest a response boundary. The ranking is a distance,
        so ``acquisition`` is None. A limit request defines no response region, so
        ``is_in_requested_region`` and ``used_region_fallback`` are None (not reported).
        ``proposed_candidates`` is the drawn pool size, and ``novel_candidates`` is the
        number of pool rows left after the novelty filter, in every returned selection.
        An all-known pool gives ``novel_candidates == 0`` and no design.

    Raises
    ------
    ValueError
        If the candidate count, limits, cutoffs, growth rate, model data, ledger, or
        sampler output is invalid. If no candidate has a finite nonnegative margin.
    TypeError
        If ``measure_index`` or the candidate count is not an integer.

    Notes
    -----
    The function grows and clips the training box, predicts a candidate pool, and
    retains designs near either requested limit. It applies the adaptive cutoff, then
    maximizes distance to the nearest training design.

    The function divides the absolute predicted-response distance to the nearer limit by
    ``measure_normalization_factor``. Cutoff values therefore have no response units.
    The divisor first uses a positive finite limit span.
    If that scale is unusable, it tries the absolute upper limit, then the absolute lower
    limit, then one.
    Observation-based normalization is disabled for this calculation.
    The cutoff starts at ``minimum_tolerance_cutoff``.
    If no candidate qualifies, the function increases the threshold tenfold, without
    exceeding ``maximum_tolerance_cutoff``. If none meets that maximum, it selects the
    nearest valid candidate.
    The maximum bounds threshold expansion. It does not bound the returned candidate's
    distance.
    This fallback preserves a proposal when the candidate pool misses a narrow boundary
    region.

    The first output index is zero. Maximin chooses the candidate farthest from its
    nearest training design.
    A mapping stores option names and values.
    Tolerance sets the initial preference for closeness to a boundary.
    Clipping restricts the grown box to the design space by replacing bounds beyond its coordinate
    intervals.
    """

    count = _candidate_count(acquisition_parameters, design_space.dimension)
    lower = _limit(lower_limit, measure_index, -np.inf)
    upper = _limit(upper_limit, measure_index, np.inf)
    if lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    training, training_measure = _training(model, design_space, measure_index)
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)
    good = (training_measure >= lower) & (training_measure <= upper)
    region_points = training[good] if np.any(good) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng(rng)
    candidates = _draw_box_sample(sampling_function, region, count, generator, sampling_options)
    proposed_count = candidates.shape[0]
    if known is not None:
        candidates = candidates[_novel(candidates, known)]
    novel_count = candidates.shape[0]
    if not novel_count:
        return CandidateSelection(
            candidates, proposed_candidates=proposed_count, novel_candidates=novel_count
        )
    margin = _margin_to_limits(_predict_measure(model, candidates, measure_index), lower, upper)
    selected = candidates[_cutoff(margin, minimum_tolerance_cutoff, maximum_tolerance_cutoff)]
    index = select_max_distance(
        training,
        selected,
        1,
        metric=distance_metric,
        distance_options=distance_options,
    )[0]
    return CandidateSelection(
        selected[index : index + 1],
        proposed_candidates=proposed_count,
        novel_candidates=novel_count,
    )


def sample_exploration_random(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    region_growth_rate: float = 0.1,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Sample a maximin design in the requested predicted-measure region.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted surrogate retaining training designs and measures.
    design_space : Box
        Bounds for new candidates. Historical training designs can lie outside them.
    measure_index : int
        Zero-based predicted-output column defining the requested region.
    lower_limit, upper_limit : array_like or None
        Scalar or per-measure region limits; at least one must be supplied.
        If both are supplied, the sampler targets the interval, including both
        boundaries. If only upper is supplied, it targets predictions strictly above it.
        If only lower is supplied, it targets predictions strictly below it.
    acquisition_parameters : int, mapping, or None, default=None
        Positive candidate count or mapping containing ``NumberOfCandidates``. None
        selects :func:`default_candidate_count` of the design dimension.
    sampling_function : BoxSamplingFunction, optional
        Candidate sampler receiving the grown regional box.
    sampling_options : mapping, optional
        Keyword settings forwarded to ``sampling_function``.
    region_growth_rate : float
        Nonnegative growth applied to the relevant training-data box.
    distance_metric : str, default="euclidean"
        SciPy distance name used for maximin selection.
    distance_options : mapping, optional
        Metric-specific settings forwarded to the distance calculation.
    rng : numpy.random.Generator | int | None
        Generator controlling sampling.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the maximin in-region candidate, or
        the candidate closest to the region. ``is_in_requested_region`` labels the
        selected row, and ``used_region_fallback`` is True when no eligible candidate
        belonged to the region. The ranking is a distance, so ``acquisition`` is None.
        An empty eligible pool returns no design, no labels, and no fallback.
        ``proposed_candidates`` is the drawn pool size, and ``novel_candidates`` is the
        number of pool rows left after the novelty filter, in every returned selection.

    Raises
    ------
    ValueError
        If both limits are missing. If a limit, the candidate count, the growth rate, the
        model data, the ledger, or the sampler output is invalid.
    TypeError
        If ``measure_index`` or the candidate count is not an integer.

    Notes
    -----
    If training observations belong to the region, the sampler grows their design
    bounding box. If none belong, it grows the bounding box of all training
    observations. It classifies candidate predictions against the requested region.
    If eligible candidates belong, it chooses the largest nearest-training distance
    among them. If none belong, it chooses the candidate with the smallest
    predicted-response distance to the region.
    This fallback can return a one-sided boundary point, which is outside the strict
    region.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    The first output index is zero. Maximin chooses the candidate farthest from its
    nearest training design.
    A mapping stores option names and their values. The region is defined by predicted
    responses, not confirmed new observations.
    """

    count = _candidate_count(acquisition_parameters, design_space.dimension)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    training, training_measure = _training(model, design_space, measure_index)
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)
    in_region, _ = _region_membership_and_margin(training_measure, lower, upper)
    region_points = training[in_region] if np.any(in_region) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng(rng)
    candidates = _draw_box_sample(sampling_function, region, count, generator, sampling_options)
    proposed_count = candidates.shape[0]
    if known is not None:
        candidates = candidates[_novel(candidates, known)]
    novel_count = candidates.shape[0]
    if not novel_count:
        return CandidateSelection(
            candidates,
            used_region_fallback=False,
            proposed_candidates=proposed_count,
            novel_candidates=novel_count,
        )
    candidate_measure = _predict_measure(model, candidates, measure_index)
    valid, margin = _region_membership_and_margin(candidate_measure, lower, upper)
    if np.any(valid):
        valid_candidates = candidates[valid]
        selected = select_max_distance(
            training,
            valid_candidates,
            1,
            metric=distance_metric,
            distance_options=distance_options,
        )[0]
        return CandidateSelection(
            valid_candidates[selected : selected + 1],
            is_in_requested_region=np.array([True]),
            used_region_fallback=False,
            proposed_candidates=proposed_count,
            novel_candidates=novel_count,
        )
    selected = int(np.argmax(margin))
    return CandidateSelection(
        candidates[selected : selected + 1],
        is_in_requested_region=np.array([False]),
        used_region_fallback=True,
        proposed_candidates=proposed_count,
        novel_candidates=novel_count,
    )


def _line_inputs(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object,
    vector_norm: float,
    selector: InitialPointSelector,
    selector_options: Mapping[str, object] | None,
    direction_sampler: DirectionSamplingFunction,
    direction_options: Mapping[str, object] | None,
    rng: np.random.Generator,
    *,
    exploration: bool,
) -> tuple[FloatArray, FloatArray, FloatArray, float | None, float | None, FloatArray, IntArray]:
    """Select bounded ray starts and return owned unit directions for regional search.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with finite paired designs and responses.
    design_space : Box
        Permitted domain for selected starts and the later line search.
    measure_index : int
        Zero-based response column used to choose a training region.
    lower_limit, upper_limit : real scalar, array_like, or None
        Shared or output-specific limits. Exploration permits one absent side.
    acquisition_parameters : real scalar, mapping, or None
        Requested number of rays, read from the candidate-count option. None selects
        ``max(1, default_candidate_count(d) // rows_per_ray)``, with 85 rows per ray for
        the limit search and 84 for the exploration search.
    vector_norm : float
        Direction norm order, at least one. Positive infinity selects the maximum norm.
    selector, direction_sampler : callable
        Collaborators that select training indices and provide finite nonzero directions.
    selector_options, direction_options : mapping or None
        Keyword options for the corresponding collaborators.
    rng : numpy.random.Generator
        Generator passed to both collaborators.
    exploration : bool
        Select the requested response region when true.
        Otherwise select training rows between the response limits.

    Returns
    -------
    tuple
        Training designs, clipped starts, unit directions, the selected scalar limits, the
        distinct clipped start rows, and the index of the start row of each ray.
        Design arrays have one row per design and one column per coordinate.
        Training designs retain all observations; starts and directions have one row per
        ray, and ``starts`` equals ``start_rows[start_of_ray]``.

    Raises
    ------
    TypeError
        If the candidate count is not an integer.
    ValueError
        If the candidate count is below one, or training data, limits, norm order, selected
        indices, or directions are invalid.

    Notes
    -----
    The function prefers training rows in the requested response region. It uses all rows
    when the region is empty. It divides each direction by its largest magnitude before
    it applies the requested norm. This preserves the ray while avoiding overflow and
    underflow from finite scale extremes.
    New direction arrays preserve buffers owned by the sampling collaborator.

    The default selector draws start indices with replacement, so many rays share a start.
    The distinct start rows let a sampler predict each start once for both ray searches.
    """
    rows_per_ray = (
        _EXPLORATION_LINE_SEARCH_ROWS_PER_RAY if exploration else _LIMIT_LINE_SEARCH_ROWS_PER_RAY
    )
    count = _candidate_count(acquisition_parameters, design_space.dimension, rows_per_ray)
    if np.isnan(vector_norm) or vector_norm < 1:
        raise ValueError("vector_norm must be at least one or positive infinity")
    lower = (
        None if exploration and lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    )
    upper = (
        None if exploration and upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    )
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    training, training_measure = _training(model, design_space, measure_index)
    if exploration:
        appropriate, _ = _region_membership_and_margin(training_measure, lower, upper)
    else:
        assert lower is not None and upper is not None
        appropriate = (training_measure >= lower) & (training_measure <= upper)
    starts_available = training[appropriate] if np.any(appropriate) else training
    selected_indices = np.asarray(
        selector(
            starts_available.shape[0],
            count,
            rng,
            **dict(selector_options or {}),
        )
    )
    if (
        selected_indices.shape != (count,)
        or not np.issubdtype(selected_indices.dtype, np.integer)
        or np.any(selected_indices < 0)
        or np.any(selected_indices >= starts_available.shape[0])
    ):
        raise ValueError("initial_point_selector returned invalid indices")
    distinct, start_of_ray = np.unique(selected_indices, return_inverse=True)
    start_rows = np.clip(starts_available[distinct], design_space.lower, design_space.upper)
    starts = start_rows[start_of_ray]
    directions = _real_numeric_array(
        direction_sampler(
            count,
            design_space.dimension,
            rng,
            **dict(direction_options or {}),
        ),
        "direction_sampling_function",
    )
    if directions.shape != starts.shape or np.any(~np.isfinite(directions)):
        raise ValueError("direction_sampling_function returned an invalid matrix")
    magnitude = np.max(np.abs(directions), axis=1)
    if np.any(magnitude == 0):
        raise ValueError("direction_sampling_function returned a zero direction")
    scaled = directions / magnitude[:, None]
    norms = np.linalg.norm(scaled, ord=vector_norm, axis=1)
    return training, starts, scaled / norms[:, None], lower, upper, start_rows, start_of_ray


def sample_limit_line_search(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    vector_norm: float = 2.0,
    max_line_search_iterations: int = 20,
    initial_point_selector: InitialPointSelector = random_initial_point_selector,
    initial_point_selection_options: Mapping[str, object] | None = None,
    direction_sampling_function: DirectionSamplingFunction = uniform_direction_sampler,
    direction_sampling_options: Mapping[str, object] | None = None,
    minimum_tolerance_cutoff: float = 1e-6,
    maximum_tolerance_cutoff: float = 1e-1,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Search both ray directions for predicted limit-boundary points.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted surrogate retaining training designs and measures.
    design_space : Box
        Bounds for new proposals. Historical training designs can lie outside them.
    measure_index : int
        Zero-based predicted-output column used for limit classification.
    lower_limit, upper_limit : array_like
        Requested finite or infinite response interval.
    acquisition_parameters : int, mapping, or None, default=None
        Number of start/direction pairs (rays), or a mapping containing
        ``NumberOfCandidates``. None selects ``max(1, default_candidate_count(d) // 85)``
        rays: 11,764 up to 15 design variables. One ray predicts at most 85 rows at the
        default 20 iterations (its start, 41 probes in each direction, and its two final
        endpoints), so the default has the prediction budget of one default random pool.
        More rays give more boundary points for the maximin choice; the work grows in
        proportion to the count.
    vector_norm : float
        Norm used to normalize sampled directions; at least one.
    max_line_search_iterations : int
        Iteration limit for each regional ray search.
    initial_point_selector : InitialPointSelector, optional
        Callback choosing training-row indices as ray starts. The default samples with replacement.
        Repeated indices are permitted; selected starts are projected into the proposal box.
    initial_point_selection_options : mapping, optional
        Keyword settings forwarded to ``initial_point_selector``. Set ``replace=False``
        with the default selector for distinct indices when enough training rows are
        available.
    direction_sampling_function : DirectionSamplingFunction, optional
        Callback generating one direction vector per selected start.
    direction_sampling_options : mapping, optional
        Keyword settings forwarded to ``direction_sampling_function``.
    minimum_tolerance_cutoff, maximum_tolerance_cutoff : float
        Positive dimensionless thresholds for normalized distance to the response boundary.
        Defaults are 1e-6 and 1e-1. The maximum limits threshold expansion.
        If no candidate meets it, the nearest valid candidate remains available.
    distance_metric : str, default="euclidean"
        SciPy distance name used for the final maximin selection.
    distance_options : mapping, optional
        Metric-specific settings forwarded to the distance calculation.
    rng : numpy.random.Generator | int | None
        Generator controlling start and direction choices.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the candidate maximizing distance from
        training designs among those passing the adaptive cutoff. If none meets the maximum
        cutoff, the valid candidate nearest a response boundary. The ranking is a distance,
        so ``acquisition`` is None. A limit request defines no response region, so
        ``is_in_requested_region`` and ``used_region_fallback`` are None (not reported).

    Raises
    ------
    ValueError
        If the ray count, limits, norm order, cutoffs, model data, ledger, selected
        indices, or directions are invalid. If no candidate has a finite nonnegative
        margin.
    TypeError
        If ``measure_index`` or the ray count is not an integer.

    Notes
    -----
    The function chooses starts and normalized directions, searches both rays for
    response-limit crossings, and selects a candidate that passes the cutoff and lies
    farthest from its nearest training design. The two searches share their starts, so
    the function predicts each distinct start once and passes the states to both
    searches. The final endpoints are predicted again for the cutoff margin.

    The function divides the absolute predicted-response distance to the nearer limit by
    ``measure_normalization_factor``. Cutoff values therefore have no response units.
    The divisor first uses a positive finite limit span.
    If that scale is unusable, it tries the absolute upper limit, then the absolute lower
    limit, then one.
    Observation-based normalization is disabled for this calculation.
    The cutoff starts at ``minimum_tolerance_cutoff``.
    If no candidate qualifies, the function increases the threshold tenfold, without
    exceeding ``maximum_tolerance_cutoff``. If none meets that maximum, it selects the
    nearest valid candidate.
    The maximum bounds threshold expansion. It does not bound the returned candidate's
    distance.
    This fallback preserves a proposal when the candidate pool misses a narrow boundary
    region.

    The function projects selected training starts into the proposal box without
    changing observations.
    A ray extends from this bounded start along one normalized direction.
    A ray point ``start + step * direction`` at the box-boundary step can round past the
    box face by one unit in the last place. The function clips each ray point to the box,
    so every candidate is a valid proposal. The line search evaluates each returned ray
    point and raises for a point that is not finite, so the clip removes only this rounding
    excess.
    Maximin chooses the candidate farthest from its nearest training design. The first
    output index is zero.
    A mapping stores option names and their values.
    """

    generator = np.random.default_rng(rng)
    training, starts, directions, lower, upper, start_rows, start_of_ray = _line_inputs(
        model,
        design_space,
        measure_index,
        lower_limit,
        upper_limit,
        acquisition_parameters,
        vector_norm,
        initial_point_selector,
        initial_point_selection_options,
        direction_sampling_function,
        direction_sampling_options,
        generator,
        exploration=False,
    )
    assert lower is not None and upper is not None
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)

    def criterion(designs: FloatArray) -> NDArray[np.bool_]:
        """Classify ray-search designs inside the requested response interval.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Trial designs.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            True where the selected predicted measure lies within both limits.
        """
        measure = _predict_measure(model, designs, measure_index)
        return (measure >= lower) & (measure <= upper)

    # Both searches start at the same rays, so each distinct start is predicted once.
    start_state = criterion(start_rows)[start_of_ray]
    positive, _ = region_limit_line_search(
        criterion,
        starts,
        directions,
        design_space,
        max_iterations=max_line_search_iterations,
        initial_state=start_state,
    )
    negative, _ = region_limit_line_search(
        criterion,
        starts,
        -directions,
        design_space,
        max_iterations=max_line_search_iterations,
        initial_state=start_state,
    )
    # Rounding at the box-boundary step can put a ray point one unit in the last place
    # past a box face, so the points are clipped to the box. The line search has already
    # evaluated each of these ray points and rejected any that is not finite, so the clip
    # cannot hide an overflow.
    candidates = np.clip(
        np.vstack(
            (starts + positive[:, None] * directions, starts + negative[:, None] * -directions)
        ),
        design_space.lower,
        design_space.upper,
    )
    if known is not None:
        candidates = candidates[_novel(candidates, known)]
    if not candidates.shape[0]:
        return CandidateSelection(candidates)
    margin = _margin_to_limits(_predict_measure(model, candidates, measure_index), lower, upper)
    selected_candidates = candidates[
        _cutoff(margin, minimum_tolerance_cutoff, maximum_tolerance_cutoff)
    ]
    selected = select_max_distance(
        training,
        selected_candidates,
        1,
        metric=distance_metric,
        distance_options=distance_options,
    )[0]
    return CandidateSelection(selected_candidates[selected : selected + 1])


def sample_exploration_line_search(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    vector_norm: float = 2.0,
    max_line_search_iterations: int = 20,
    initial_point_selector: InitialPointSelector = random_initial_point_selector,
    initial_point_selection_options: Mapping[str, object] | None = None,
    direction_sampling_function: DirectionSamplingFunction = uniform_direction_sampler,
    direction_sampling_options: Mapping[str, object] | None = None,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Interpolate across predicted regional chords and select maximin.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted surrogate retaining training designs and measures.
    design_space : Box
        Bounds for new proposals. Historical training designs can lie outside them.
    measure_index : int
        Zero-based predicted-output column defining regional membership.
    lower_limit, upper_limit : array_like or None
        Scalar or per-measure region limits; at least one must be supplied.
        If both are supplied, the sampler targets the interval, including both
        boundaries. If only upper is supplied, it targets predictions strictly above it.
        If only lower is supplied, it targets predictions strictly below it.
    acquisition_parameters : int, mapping, or None, default=None
        Number of start/direction pairs (rays), or a mapping containing
        ``NumberOfCandidates``. None selects ``max(1, default_candidate_count(d) // 84)``
        rays: 11,904 up to 15 design variables. One ray predicts at most 84 rows at the
        default 20 iterations (its start, 41 probes in each direction, and its chord
        point), so the default has the prediction budget of one default random pool.
        More rays give more chord points for the maximin choice; the work grows in
        proportion to the count.
    vector_norm : float, default=2.0
        Norm used to normalize sampled directions; must be at least one.
    max_line_search_iterations : int, default=20
        Positive iteration limit for each regional ray search.
    initial_point_selector : InitialPointSelector, optional
        Callback choosing training-row indices as ray starts. The default samples with replacement.
        Repeated indices are permitted; selected starts are projected into the proposal box.
    initial_point_selection_options : mapping, optional
        Keyword settings forwarded to ``initial_point_selector``. Set ``replace=False``
        with the default selector for distinct indices when enough training rows are
        available.
    direction_sampling_function : DirectionSamplingFunction, optional
        Callback generating one direction vector per selected start.
    direction_sampling_options : mapping, optional
        Keyword settings forwarded to ``direction_sampling_function``.
    distance_metric : str, default="euclidean"
        SciPy distance name used for the final maximin selection.
    distance_options : mapping, optional
        Metric-specific settings forwarded to the distance calculation.
    rng : numpy.random.Generator | int | None
        Generator controlling random choices and chord interpolation.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the maximin in-region chord point, or
        the point closest to the region. ``is_in_requested_region`` labels the selected
        row, and ``used_region_fallback`` is True when no eligible point belonged to the
        region. The ranking is a distance, so ``acquisition`` is None. An empty eligible
        pool returns no design, no labels, and no fallback.

    Raises
    ------
    ValueError
        If both limits are missing. If the ray count, a limit, the norm order, the model
        data, the ledger, the selected indices, or the directions are invalid. If a chord
        point is not finite, which can occur only for a box face near the float64 limit.
    TypeError
        If ``measure_index`` or the ray count is not an integer.

    Notes
    -----
    If training observations belong to the region, the sampler chooses ray starts from
    those observations. If none belong, it chooses starts from all training
    observations. It finds predicted-region chord endpoints along sampled directions and
    interpolates candidate points across the chords. The two searches share their
    starts, so the function predicts each distinct start once and passes the states to
    both searches.
    If eligible points belong to the region, it chooses the largest nearest-training
    distance among them.
    If none belong, it chooses the point with the smallest predicted-response distance to
    the region.
    This fallback can return a one-sided boundary point, which is outside the strict
    region.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    A chord is the segment joining predicted-region endpoints along a sampled line.
    The function projects selected training starts into the proposal box without changing
    observations. A chord point with the fraction ``t`` in ``[0, 1)`` is the weighted sum
    ``(1 - t) * first + t * second`` of the endpoints. Each term is at most the larger
    endpoint magnitude, so the sum cannot overflow before its final rounding. The equal form
    ``first + t * (second - first)`` can overflow in the difference: on the box
    ``[-1e308, 1e308]`` the difference is ``-2e308``, outside the float64 range. The weighted
    sum is also the form of the Rust port. A chord point that is still not finite raises
    instead of being clipped. Rounding of a ray point at the box-boundary step, or of the
    chord interpolation, can leave the box by one unit in the last place. The function clips
    each finite chord point to the box, so every candidate is a valid proposal.
    Maximin chooses the candidate farthest from its nearest training design. The first
    output index is zero.
    A mapping stores option names and their values.
    """

    generator = np.random.default_rng(rng)
    training, starts, directions, lower, upper, start_rows, start_of_ray = _line_inputs(
        model,
        design_space,
        measure_index,
        lower_limit,
        upper_limit,
        acquisition_parameters,
        vector_norm,
        initial_point_selector,
        initial_point_selection_options,
        direction_sampling_function,
        direction_sampling_options,
        generator,
        exploration=True,
    )
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)

    def criterion(designs: FloatArray) -> NDArray[np.bool_]:
        """Classify ray-search designs inside the requested response region.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Trial designs.

        Returns
        -------
        ndarray of bool, shape (n_samples,)
            Regional membership for each trial.
        """
        return _region_membership_and_margin(
            _predict_measure(model, designs, measure_index), lower, upper
        )[0]

    # Both searches start at the same rays, so each distinct start is predicted once.
    start_state = criterion(start_rows)[start_of_ray]
    positive, _ = region_limit_line_search(
        criterion,
        starts,
        directions,
        design_space,
        max_iterations=max_line_search_iterations,
        initial_state=start_state,
    )
    negative, _ = region_limit_line_search(
        criterion,
        starts,
        -directions,
        design_space,
        max_iterations=max_line_search_iterations,
        initial_state=start_state,
    )
    first = starts + positive[:, None] * directions
    second = starts + negative[:, None] * -directions
    fraction = generator.random(size=(starts.shape[0], 1))
    # The weighted sum cannot overflow before its final rounding; second - first can.
    with np.errstate(over="ignore"):
        candidates = (1.0 - fraction) * first + fraction * second
    if not np.all(np.isfinite(candidates)):
        raise ValueError(
            "a chord point is not finite, outside the float64 range; rescale the coordinates"
        )
    # Rounding can put a chord point one unit in the last place past a box face.
    candidates = np.clip(candidates, design_space.lower, design_space.upper)
    if known is not None:
        candidates = candidates[_novel(candidates, known)]
    if not candidates.shape[0]:
        return CandidateSelection(candidates, used_region_fallback=False)
    valid, margin = _region_membership_and_margin(
        _predict_measure(model, candidates, measure_index), lower, upper
    )
    if np.any(valid):
        valid_candidates = candidates[valid]
        selected = int(
            select_max_distance(
                training,
                valid_candidates,
                1,
                metric=distance_metric,
                distance_options=distance_options,
            )[0]
        )
        return CandidateSelection(
            valid_candidates[selected : selected + 1],
            is_in_requested_region=np.array([True]),
            used_region_fallback=False,
        )
    selected = int(np.argmax(margin))
    return CandidateSelection(
        candidates[selected : selected + 1],
        is_in_requested_region=np.array([False]),
        used_region_fallback=True,
    )


def _single_measure_prediction(
    model: RetainedPredictionModel,
    designs: FloatArray,
    measure_index: int,
) -> Prediction:
    """Return one predicted output with aligned uncertainty and its quantity name.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted predictor for the acquisition calculation.
    designs : ndarray of shape (n_candidates, n_dimensions)
        Candidate coordinates.
    measure_index : int
        Zero-based response column.

    Returns
    -------
    Prediction
        One mean column and its uncertainty column, when available.
        Unavailable uncertainty remains ``None``.

    Raises
    ------
    ValueError
        If the prediction has incorrect row alignment or lacks the selected output.
    IndexError
        If a model with ``predict_latent_selected`` has no output ``measure_index``. The
        samplers check the index against the training responses first, so a consistent
        model does not raise it.

    Notes
    -----
    The function requests latent uncertainty only from a model that provides
    ``predict_latent`` or ``predict_latent_selected``. Latent uncertainty describes the
    underlying response without observation noise. Generic predictors retain their
    ordinary prediction contract. The function keeps the quantity name so acquisition
    functions can validate the uncertainty they use.

    A model that provides ``predict_latent_selected`` computes only the requested output.
    Other models predict every output, and the function keeps the requested column.
    """
    if getattr(model, "predict_latent_selected", None) is not None:
        return validate_prediction_batch(
            _acquisition_prediction(model, designs, measure_index), designs.shape[0], 1
        )
    prediction = _acquisition_prediction(model, designs)
    deviation = prediction.standard_deviation
    if prediction.mean.shape[0] != designs.shape[0] or measure_index >= prediction.mean.shape[1]:
        raise ValueError("model prediction does not contain an aligned requested measure")
    return Prediction(
        prediction.mean[:, measure_index : measure_index + 1],
        None if deviation is None else deviation[:, measure_index : measure_index + 1],
        prediction.uncertainty_kind,
    )


def _is_builtin_gaussian_process(model: RetainedPredictionModel) -> bool:
    """Return True for a built-in GP with deterministic predictions, also when wrapped.

    Parameters
    ----------
    model : RetainedPredictionModel
        Model that a sampler received.

    Returns
    -------
    bool
        True when ``model`` is exactly a :class:`GaussianProcessSurrogate`, or exactly the
        ``AcquisitionModel`` wrapper of ``train_top_down`` around one, and every fitted
        output uses a native kernel and a native basis. Subclasses are excluded, because
        they can override the prediction methods. Callable kernels and bases are
        excluded, because they are caller functions: equal designs do not guarantee equal
        values or an unchanged state of such a function.

    Notes
    -----
    A built-in GP with native families is deterministic, and its latent and response
    means are the same values: the uncertainty kind changes only the variance. A sampler
    may therefore read the mean of a constraint from the stored latent prediction of the
    objective at the same design. The function imports the wrapper class at call time,
    because the ``top_down`` module imports this module.
    """
    from designoptpy.surrogate.top_down import AcquisitionModel

    inner = model.model if type(model) is AcquisitionModel else model
    if type(inner) is not GaussianProcessSurrogate:
        return False
    # The fitted families, not the configured ones: a recovery fit can use other families.
    return all(not callable(fit.kernel) and not callable(fit.basis) for fit in inner._output_fits)


def _optimized_trial_designs(
    optimizer: InternalAcquisitionOptimizer,
    acquisition: ScalarAcquisition,
    constraint: ConstraintFunction | None,
    design_space: Box,
    starts: FloatArray,
    generator: np.random.Generator,
    optimizer_options: Mapping[str, object] | None,
    nonconvergence: Literal["use_candidate", "error"],
    known: FloatArray | None,
) -> tuple[
    FloatArray,
    FloatArray,
    AcquisitionOptimizationResult,
    tuple[AcquisitionOptimizationResult, ...],
    BoolArray,
]:
    """Refine every trial start and return the novel refined designs with their objectives.

    Parameters
    ----------
    optimizer : InternalAcquisitionOptimizer
        Bounded optimizer invoked independently for every start.
    acquisition, constraint : callable
        Score to maximize and optional residual constrained to be nonpositive.
    design_space : Box
        Bounds of every refined design.
    starts : ndarray of shape (n_trials, n_dimensions)
        Validated trial starts.
    generator : numpy.random.Generator
        Random source passed to the optimizer.
    optimizer_options : mapping or None
        Keyword settings forwarded to every optimizer call.
    nonconvergence : {"use_candidate", "error"}
        Policy for reported nonconvergence.
    known : ndarray or None
        Rows to exclude, from ``_excluded_rows``.

    Returns
    -------
    designs : ndarray of shape (n_novel, n_dimensions)
        Novel refined designs in trial order.
    objective : ndarray of shape (n_novel,)
        Minimized negative acquisition of each design.
    optimizer_result : AcquisitionOptimizationResult
        Every optimizer output in trial order, before novelty filtering, with the
        combined convergence and work evidence. See Notes.
    trial_results : tuple of AcquisitionOptimizationResult
        One record per trial, in trial order: the endpoint and the evidence that the
        optimizer reported, before the start replacement. A coordinate-only optimizer
        gives a record with only the endpoint and its objective.
    used_start_fallback : ndarray of bool, shape (n_trials,)
        True where the start replaced the endpoint. All False when ``known`` is None.

    Raises
    ------
    ValueError
        If an optimizer result is not one finite in-box design with a finite scalar objective.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    A refinement can reach a known design or repeat an earlier refinement of the call.
    When repeats are disabled, the function replaces such a refinement by its start if
    that start is neither known nor a repeat of an earlier start. Both novelty masks use
    the original rows: ``~_novel(endpoints, known) & _novel(starts, known)``. The
    replacement keeps the number of trial designs close to the trial count. The function
    then removes the rows that remain known or repeated. A start is not compared with the
    endpoints of other trials, so a replacing start that equals a kept earlier endpoint
    stays True in the mask and the final filter removes it.

    The combined record follows ``scipy_uncertainty_optimizer``, which also runs one
    local optimization per start. ``converged`` is True only when every start reported
    convergence, False when any start reported nonconvergence, and None otherwise.
    Query rows and iterations are sums, or None when any start did not report them.
    Status codes are concatenated in trial order. A coordinate-only optimizer, which
    returns a design and an objective, reports none of this evidence.
    """
    settings = dict(optimizer_options or {})
    optimized = np.empty_like(starts)
    objective = np.empty(starts.shape[0], dtype=float)
    reports: list[AcquisitionOptimizationResult | None] = []
    trial_results: list[AcquisitionOptimizationResult] = []
    for index, start in enumerate(starts):
        optimizer_result = optimizer(
            acquisition, design_space, start, constraint, generator, **settings
        )
        if isinstance(optimizer_result, AcquisitionOptimizationResult):
            accepted = accepted_optimizer_designs(
                optimizer_result, design_space, nonconvergence=nonconvergence
            )
            if accepted.shape != (1, design_space.dimension) or optimizer_result.objective is None:
                raise ValueError("optimizer result must contain one candidate and objective")
            candidate, candidate_objective = accepted[0], optimizer_result.objective[0]
            reports.append(optimizer_result)
        else:
            candidate, candidate_objective = optimizer_result
            reports.append(None)
        point = np.asarray(candidate)
        value = np.asarray(candidate_objective)
        if (
            np.iscomplexobj(point)
            or point.shape != (design_space.dimension,)
            or np.any(~np.isfinite(point))
            or not design_space.classify(point[None, :])[0][0]
            or value.ndim != 0
            or np.iscomplexobj(value)
            or not np.isfinite(value)
        ):
            raise ValueError("optimizer must return a finite in-box point and scalar objective")
        optimized[index], objective[index] = point, float(value)
        # The trial record keeps the endpoint; a later start replacement does not change it.
        trial_results.append(
            optimizer_result
            if isinstance(optimizer_result, AcquisitionOptimizationResult)
            else AcquisitionOptimizationResult(
                optimized[index][None, :], objective[index : index + 1]
            )
        )

    # Combine the per-start evidence before the novelty step changes any row.
    reported = [report for report in reports if report is not None]
    complete = len(reported) == len(reports)

    def total(counts: list[int | None]) -> int | None:
        """Sum per-start counts, or return None when any start did not report its count.

        Parameters
        ----------
        counts : list of int or None
            Nonnegative count of each reporting start; None marks an unreported count.

        Returns
        -------
        int or None
            Sum over all starts, or None when a start reported nothing or no count.
        """
        if not complete or any(count is None for count in counts):
            return None
        return sum(count for count in counts if count is not None)

    if any(report.converged is False for report in reported):
        converged: bool | None = False
        reason = "nonconvergence"
    elif complete and all(report.converged is True for report in reported):
        converged = True
        reason = "converged"
    else:
        converged = None
        reason = "unreported"
    combined = AcquisitionOptimizationResult(
        optimized,
        objective,
        converged,
        reason,
        total([report.predictor_rows for report in reported]),
        total([report.optimizer_iterations for report in reported]),
        tuple(code for report in reported for code in report.status_codes),
    )

    # Start replacement: both masks use the original rows, before any replacement.
    fallback = np.zeros(starts.shape[0], dtype=bool)
    if known is not None:
        fallback = ~_novel(optimized, known) & _novel(starts, known)
        if np.any(fallback):
            optimized[fallback] = starts[fallback]
            objective[fallback] = -acquisition(starts[fallback])
    eligible = _novel(optimized, known)
    return optimized[eligible], objective[eligible], combined, tuple(trial_results), fallback


def sample_limit_optimal_acquisition(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    batch_trial_size: int = 10,
    acquisition_function: LimitAcquisition = gaussian_straddle_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Optimize Gaussian limit acquisition from a batch of trial starts.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted probabilistic surrogate retaining training data.
    design_space : Box
        Bounded domain for trial starts and local optimization.
    measure_index : int
        Zero-based prediction column used by the limit acquisition.
    lower_limit, upper_limit : array_like or None
        Response limits used by the acquisition.
    acquisition_parameters : float, mapping, or None, default=None
        Nonnegative exploration factor or mapping containing ``ExplorationFactor``. None
        selects 0.5.
    sampling_function : BoxSamplingFunction, optional
        Trial-start sampler receiving ``design_space``.
    sampling_options : mapping, optional
        Keyword settings forwarded to ``sampling_function``.
    batch_trial_size : int
        Positive number of independently optimized starts.
    acquisition_function : LimitAcquisition, optional
        Callback scoring selected-output predictions relative to both limits.
    acquisition_options : mapping, optional
        Keyword settings forwarded to ``acquisition_function``.
    optimizer : InternalAcquisitionOptimizer, optional
        Bounded optimizer invoked independently for every trial start.
    optimizer_options : mapping, optional
        Keyword settings forwarded to ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` predicts each forward-difference gradient in one
        call; see :func:`scipy_internal_acquisition_optimizer` for its rounding tradeoff.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept finite in-box candidates after reported nonconvergence, or raise RuntimeError.
        Coordinate/objective-only callbacks provide no convergence evidence and remain accepted.
        Configuration and callback errors propagate under either policy.
    rng : numpy.random.Generator | int | None
        Generator controlling trial starts and stochastic optimizers.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the optimized candidate with the
        smallest optimizer objective. ``acquisition`` holds its limit-acquisition value,
        and ``optimizer_result`` combines the evidence of every trial optimization.
        ``trial_results`` holds one record per trial with its endpoint before the start
        replacement, and ``used_start_fallback`` marks the trials whose start replaced
        the endpoint (rule in :class:`CandidateSelection`). Both are set also when no
        design is returned. A limit request defines no response region, so
        ``is_in_requested_region`` and ``used_region_fallback`` are None (not reported).

    Raises
    ------
    ValueError
        If the exploration factor, limits, trial count, model data, ledger, sampler
        output, acquisition values, or optimizer results are invalid.
    TypeError
        If ``measure_index`` or ``batch_trial_size`` is not an integer, or an optimizer
        option is unsupported.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    The function optimizes the limit-acquisition callback from each supplied start.
    It chooses the candidate with the lowest negative acquisition objective.
    It applies the configured policy to reported nonconvergence. A useful bounded
    candidate can exist before convergence; accepting it does not certify acquisition
    optimality. Standalone calls permit repeats; workflow callers can exclude ledger
    coordinates.

    Acquisition assigns a score for the next evaluation; the negative score becomes the
    minimization objective.
    The first output index is zero. A mapping stores option names and their values.
    A stochastic optimizer uses random choices; its result depends on the supplied
    random generator state.
    """

    _training(model, design_space, measure_index)
    factor = _exploration_factor(acquisition_parameters)
    lower = _limit(lower_limit, measure_index, -np.inf)
    upper = _limit(upper_limit, measure_index, np.inf)
    if lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    count = validate_integer(batch_trial_size, "batch_trial_size", minimum=1)
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)
    generator = np.random.default_rng(rng)
    starts = _draw_box_sample(sampling_function, design_space, count, generator, sampling_options)
    options = dict(acquisition_options or {})

    def acquisition(designs: FloatArray) -> FloatArray:
        """Evaluate limit acquisition for the selected predicted measure.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Candidate designs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Acquisition score for each candidate.
        """
        return _real_numeric_array(
            acquisition_function(
                _single_measure_prediction(model, designs, measure_index),
                np.array([lower]),
                np.array([upper]),
                factor,
                **options,
            ),
            "acquisition_function",
        ).reshape(-1)

    optimized, objective, optimizer_result, trial_results, used_start = _optimized_trial_designs(
        optimizer,
        acquisition,
        None,
        design_space,
        starts,
        generator,
        optimizer_options,
        nonconvergence,
        known,
    )
    if not optimized.shape[0]:
        return CandidateSelection(
            optimized,
            np.empty(0, dtype=np.float64),
            optimizer_result=optimizer_result,
            trial_results=trial_results,
            used_start_fallback=used_start,
        )
    selected = int(np.argmin(objective))
    # The objective is the negative acquisition, so its negation is the acquisition value.
    return CandidateSelection(
        optimized[selected : selected + 1],
        -objective[selected : selected + 1],
        optimizer_result=optimizer_result,
        trial_results=trial_results,
        used_start_fallback=used_start,
    )


def sample_exploration_optimal_acquisition(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: ArrayLike | None,
    upper_limit: ArrayLike | None,
    acquisition_parameters: object = None,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    batch_trial_size: int = 10,
    acquisition_function: LimitAcquisition = gaussian_straddle_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Optimize pure uncertainty subject to a predicted response region.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted probabilistic surrogate retaining training data.
    design_space : Box
        Bounded domain for trial starts and constrained local optimization.
    measure_index : int
        Zero-based prediction column defining uncertainty and feasibility.
    lower_limit, upper_limit : array_like or None
        Scalar or per-measure region limits; at least one must be supplied.
        If both are supplied, the sampler targets the interval, including both
        boundaries. If only upper is supplied, it targets predictions strictly above it.
        If only lower is supplied, it targets predictions strictly below it.
    acquisition_parameters : object, optional
        Accepted for the common strategy signature and otherwise ignored.
    sampling_function : BoxSamplingFunction, optional
        Trial-start sampler receiving ``design_space``.
    sampling_options : mapping, optional
        Keyword settings forwarded to ``sampling_function``.
    batch_trial_size : int
        Positive number of independently optimized starts.
    acquisition_function : LimitAcquisition, optional
        Callback evaluated with infinite limits and exploration factor infinity
        to obtain pure predictive uncertainty.
    acquisition_options : mapping, optional
        Keyword settings forwarded to ``acquisition_function``.
    optimizer : InternalAcquisitionOptimizer, optional
        Constrained optimizer invoked independently for every trial start.
    optimizer_options : mapping, optional
        Keyword settings forwarded to ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` predicts each forward-difference gradient in one
        call; see :func:`scipy_internal_acquisition_optimizer` for its rounding tradeoff.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept finite in-box candidates after reported nonconvergence, or raise RuntimeError.
        Coordinate/objective-only callbacks provide no convergence evidence and remain accepted.
        Configuration and callback errors propagate under either policy.
    rng : numpy.random.Generator | int | None
        Generator controlling starts and stochastic optimization.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    CandidateSelection
        ``designs`` of shape (0 or 1, n_dimensions): the best optimized candidate in the
        requested region; if none is in it, the optimizer's lowest-objective candidate.
        ``acquisition`` holds its predictive uncertainty, ``is_in_requested_region`` labels
        it with the package membership rule (closed interval, open one-sided exterior), and
        ``used_region_fallback`` is True when no eligible candidate was in the region.
        ``optimizer_result`` combines the evidence of every trial optimization.
        ``trial_results`` holds one record per trial with its endpoint before the start
        replacement, and ``used_start_fallback`` marks the trials whose start replaced
        the endpoint (rule in :class:`CandidateSelection`). An empty eligible pool
        returns no design, no labels, and no fallback, but keeps the trial evidence.

    Raises
    ------
    ValueError
        If both limits are None. If a limit, the trial count, the model data, the
        ledger, the sampler output, the acquisition values, or the optimizer results are
        invalid. If the optimizer method ignores constraints. The missing-region check
        runs before any sampling or prediction, as in the random and line-search
        samplers.
    TypeError
        If ``measure_index`` or ``batch_trial_size`` is not an integer, or an optimizer
        option is unsupported.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    The function optimizes acquisition with the requested predicted-region constraint.
    It then classifies each eligible optimized candidate with the package membership
    rule of ``_region_membership_and_margin``. If any candidate is in the region, it
    ranks only those candidates by gain. If none is in it, it retains the eligible
    candidate with the lowest optimizer objective and reports the fallback.
    This fallback can return a prediction outside the requested region.
    The function retains optimizer status separately from candidate usefulness. A useful
    bounded candidate can exist before convergence.
    Accepting it does not certify acquisition optimality or predicted-region membership.

    For the built-in GP with native kernels and bases (also inside the ``train_top_down``
    acquisition wrapper), the objective, the constraint, and the region check share one
    prediction per design: a small memo keyed by the exact design bits keeps the latest
    predictions of one optimizer iteration. This GP is deterministic and its latent and
    response means are equal, so the shared mean is the value that a separate prediction
    would give. In a measured case with 3 design variables, the memo removed 441 of 788
    model calls. Other models, and a GP with a callable kernel or basis, keep separate
    predictions, because their two means or repeated calls can differ. ``predictor_rows``
    still counts every objective query.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    Acquisition assigns a score for the next evaluation. The optimizer uses the closed
    constraint residual ``r(x) <= 0``. For one-sided requests, the function negates the
    interval deficit to constrain optimization to the corresponding exterior. The closed
    set lets a constrained optimum exist: on an open set the best point can lie on the
    excluded boundary. The closed condition also holds on a one-sided boundary, where the
    prediction equals the limit and therefore satisfies it. Such a point is not in the
    rejected side that a one-sided request asks for. The post-check therefore uses the
    strict exterior, like every other exploration sampler.
    The first output index is zero. A mapping stores option names and their values.
    A stochastic optimizer uses random choices; its result depends on the supplied
    random generator state.
    """

    del acquisition_parameters
    _training(model, design_space, measure_index)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    # Validate the region before any sampling or prediction; this raises without a limit.
    _region_membership_and_margin(np.empty(0), lower, upper)
    count = validate_integer(batch_trial_size, "batch_trial_size", minimum=1)
    known = _excluded_rows(evaluation_ledger, design_space, allow_repeated_evaluations)
    generator = np.random.default_rng(rng)
    starts = _draw_box_sample(sampling_function, design_space, count, generator, sampling_options)
    # One optimizer iteration evaluates the objective and the constraint at the iterate and
    # at one difference point per coordinate. The memo keeps these few latest predictions.
    shared = _is_builtin_gaussian_process(model)
    memo_size = 2 * (design_space.dimension + 2)
    memo: dict[tuple[tuple[int, ...], bytes], Prediction] = {}
    options = dict(acquisition_options or {})

    def prediction_of(designs: FloatArray) -> Prediction:
        """Return the latent prediction of the requested output, shared for the built-in GP.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Candidate designs.

        Returns
        -------
        Prediction
            One mean column and its latent uncertainty column. For the built-in GP, a
            design batch with the same shape and bits as a recent query returns the
            stored prediction of that query.
        """
        if not shared:
            return _single_measure_prediction(model, designs, measure_index)
        key = (designs.shape, designs.tobytes())
        prediction = memo.get(key)
        if prediction is None:
            prediction = _single_measure_prediction(model, designs, measure_index)
            if len(memo) >= memo_size:
                del memo[next(iter(memo))]
            memo[key] = prediction
        return prediction

    def predicted_mean(designs: FloatArray) -> FloatArray:
        """Return the predicted mean of the requested output.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Candidate designs.

        Returns
        -------
        ndarray of shape (n_samples,)
            The mean of the shared latent prediction for the built-in GP. Other models
            give the mean of their ordinary prediction, from ``_predict_measure``.
        """
        if shared:
            return prediction_of(designs).mean[:, 0]
        return _predict_measure(model, designs, measure_index)

    def acquisition(designs: FloatArray) -> FloatArray:
        """Evaluate pure predictive-uncertainty acquisition.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Candidate designs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Uncertainty acquisition score for each candidate.
        """
        return _real_numeric_array(
            acquisition_function(
                prediction_of(designs),
                np.array([-np.inf]),
                np.array([np.inf]),
                np.inf,
                **options,
            ),
            "acquisition_function",
        ).reshape(-1)

    # The region limits are fixed for the call, so the deficit settings are prepared once.
    region_deficit = DeficitConversionPolicy(
        lower_limit=-np.inf if lower is None else lower,
        upper_limit=np.inf if upper is None else upper,
    )

    def constraint(designs: FloatArray) -> FloatArray:
        """Return predicted-region constraint residuals.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Candidate designs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Residuals using the optimizer convention ``<= 0`` for feasibility.
        """
        deficit = region_deficit.convert(predicted_mean(designs)[:, None])[0][:, 0]
        if lower is None or upper is None:
            deficit = -deficit
        return deficit

    optimized, objective, optimizer_result, trial_results, used_start = _optimized_trial_designs(
        optimizer,
        acquisition,
        constraint,
        design_space,
        starts,
        generator,
        optimizer_options,
        nonconvergence,
        known,
    )
    if not optimized.shape[0]:
        return CandidateSelection(
            optimized,
            np.empty(0, dtype=np.float64),
            used_region_fallback=False,
            optimizer_result=optimizer_result,
            trial_results=trial_results,
            used_start_fallback=used_start,
        )
    # The post-check uses the package membership rule: a one-sided boundary is outside.
    in_region, _ = _region_membership_and_margin(predicted_mean(optimized), lower, upper)
    used_fallback = not bool(np.any(in_region))
    # Rank only region members unless no candidate is in the region (the fallback).
    ranking = objective if used_fallback else np.where(in_region, objective, np.inf)
    selected = int(np.argmin(ranking))
    # The objective is the negative acquisition, so its negation is the acquisition value.
    return CandidateSelection(
        optimized[selected : selected + 1],
        -objective[selected : selected + 1],
        is_in_requested_region=in_region[selected : selected + 1],
        used_region_fallback=used_fallback,
        optimizer_result=optimizer_result,
        trial_results=trial_results,
        used_start_fallback=used_start,
    )
