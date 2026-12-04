# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Regional samplers that propose the next design for active learning.

Active learning chooses each new expensive evaluation with a fitted surrogate model. Each
sampler here proposes at most one design for one predicted response (a measure). It returns
the design as a :class:`~designoptpy.surrogate.acquisition.CandidateSelection`, together
with the evidence of how it was chosen.

The samplers have two goals:

- A limit sampler looks for designs whose predicted response is close to a requested lower
  or upper limit. There the surrogate decides on which side of the limit a design lies, so
  a new evaluation there improves that decision most.
- An exploration sampler looks for designs inside a requested response region. Learning the
  rejected side of a limit helps the surrogate separate acceptable and rejected designs.

Each goal has three search strategies:

- Random pool: draw candidates in a grown bounding box of the relevant training designs,
  predict them, and select one.
- Line search: start rays at training designs and search both directions of each ray for a
  change of the predicted region state (see
  :func:`designoptpy.core.regions.region_limit_line_search`).
- Optimal acquisition: run one bounded local optimization (a trial) of an acquisition
  function from each of several random starts, and keep the best endpoint.

Terms:

- An acquisition function assigns each design a score for choosing the next expensive
  evaluation. The optimizers minimize the negative score.
- Maximin selection takes the candidate farthest from its nearest training design. It
  spreads the evaluations through the design space.
- A ray starts at a design and extends in one direction. A chord joins the two endpoints
  that the line search finds on the two opposite rays of one start.
- The evaluation ledger holds every evaluated design of a learning workflow, also designs
  outside a narrowed proposal box. When repeats are not allowed, a novelty filter removes
  each candidate that equals a ledger row or an earlier candidate. Equality is exact,
  coordinate by coordinate, because a distance tolerance could suppress real changes.
- The callback types (for example :class:`OptimalSamplingAcquisition`) are Protocols. A callable
  matches a Protocol by its call signature, without inheritance (structural typing).

Region membership. All exploration samplers use one rule for the predicted response ``y``:

- both limits: the closed interval ``lower <= y <= upper``;
- only an upper limit: the open exterior ``y > upper``;
- only a lower limit: the open exterior ``y < lower``.

Two limits define an acceptable interval, so its boundary belongs to it. One limit asks for
the rejected side of that boundary, so the boundary itself is excluded. The signed margin to
the nearer limit is positive inside the region, zero on its boundary, and negative outside.
When no candidate is in the region, a sampler returns a design outside it and reports this
region fallback. The random and line-search samplers then take the candidate with the
largest margin. A fallback design can lie on a one-sided boundary, which is outside the
strict region.

The optimal-acquisition exploration sampler gives its optimizer the closed condition
``r(x) <= 0``, because a constrained optimum need not exist on an open set: the best point
can lie on the excluded boundary. A one-sided boundary point satisfies the closed condition
but is not in the open exterior. The sampler therefore checks each endpoint again with the
membership rule above.

Limit cutoff. The limit samplers divide the predicted distance to the nearer limit by
:func:`designoptpy.core.measure_normalization_factor`, without its observation statistics.
The distance then has no response units. The adaptive cutoff keeps the candidates whose
distance is at most a tolerance. It starts at the minimum tolerance and grows tenfold until
a candidate qualifies, up to the maximum tolerance. If no candidate meets the maximum, the
nearest valid candidate is kept. The maximum bounds the growth of the tolerance, not the
distance of the returned candidate. This fallback keeps a proposal when the pool misses a
narrow boundary region. Maximin selection then picks one of the kept candidates.

Proposal box. Training designs can lie outside the proposal box ``design_space``. The
samplers clip training bounds and ray starts into the box and leave the observations
unchanged. Rounding of ``start + step * direction`` can put a ray point one unit in the last
place past a box face, so the line-search samplers clip their final points to the box.

Limits. Membership and closeness to a limit use predictions, which a new evaluation can
contradict. An optimizer endpoint can be useful before convergence, but accepting it does
not certify that it maximizes the acquisition.

Examples
--------
>>> import numpy as np
>>> from designoptpy.core.geometry import Box
>>> from designoptpy.surrogate import GaussianProcessSurrogate, sample_limit_random
>>> x = np.linspace(0.0, 1.0, 8).reshape(-1, 1)
>>> model = GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None)
>>> model = model.fit(x, x**2)
>>> selection = sample_limit_random(model, Box([0.0], [1.0]), 0, None, 0.25, 1000, rng=0)
>>> bool(abs(selection.designs[0, 0] - 0.5) < 0.01)
True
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


class OptimalSamplingAcquisition(Protocol):
    """Call interface of the optimal sampling acquisition, for limit and exploration requests."""

    def __call__(
        self,
        prediction: Prediction,
        lower_limits: FloatArray,
        upper_limits: FloatArray,
        exploration_factor: float,
        **options: object,
    ) -> FloatArray:
        """Score each prediction for an evaluation near the response limits.

        Parameters
        ----------
        prediction : Prediction
            Sample-major (one row per design) means and the available predictive uncertainty.
        lower_limits, upper_limits : ndarray
            Inclusive response limits, one per output. An infinite limit leaves its side unbounded.
        exploration_factor : float
            Nonnegative weight of the predictive uncertainty. Positive infinity selects the
            uncertainty alone.
        **options : object
            Named acquisition settings.

        Returns
        -------
        ndarray of shape (n_samples,)
            One score per design. A larger score ranks a design higher.
        """
        ...


class InitialPointSelector(Protocol):
    """Call interface of a selector of training-row indices for ray starts."""

    def __call__(
        self,
        number_available: int,
        number_selected: int,
        rng: np.random.Generator,
        **options: object,
    ) -> IntArray:
        """Select training-row indices for line-search starts.

        Parameters
        ----------
        number_available, number_selected : int
            Number of available training rows and of requested starts.
        rng : numpy.random.Generator
            Random source of the selection.
        **options : object
            Named selection settings.

        Returns
        -------
        ndarray of int, shape (number_selected,)
            Zero-based indices in ``[0, number_available)``. Indices can repeat.
        """
        ...


class DirectionSamplingFunction(Protocol):
    """Call interface of a generator of line-search directions."""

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
            Number of direction rows and of components per row.
        rng : numpy.random.Generator
            Random source of the directions.
        **options : object
            Named sampling settings.

        Returns
        -------
        ndarray of shape (number_directions, dimension)
            Finite, nonzero, unnormalized directions. The sampler normalizes them.
        """
        ...


class InternalAcquisitionOptimizer(Protocol):
    """Call interface of a local optimizer that refines one acquisition start.

    The optimizer maximizes the acquisition inside the box. With a constraint, a design is
    feasible where every constraint residual is at or below zero.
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
        """Refine one acquisition start under an optional predicted constraint.

        Parameters
        ----------
        acquisition : callable
            Sample-major (one row per design) score to maximize.
        design_space : Box
            Finite coordinate bounds.
        initial_design : ndarray of shape (n_dimensions,)
            Starting design inside the box.
        constraint : callable or None
            Sample-major residuals; a design is feasible where they are at or below zero. None
            means no constraint.
        rng : numpy.random.Generator
            Random source of a stochastic search.
        **options : object
            Named optimizer settings.

        Returns
        -------
        AcquisitionOptimizationResult or tuple of (ndarray, float)
            One design and its negative acquisition. The record also carries convergence and work
            evidence; a tuple reports none.
        """
        ...


def random_initial_point_selector(
    number_available: int,
    number_selected: int,
    rng: np.random.Generator,
    **options: object,
) -> IntArray:
    """Select indices uniformly at random.

    Parameters
    ----------
    number_available : int
        Number of indices in the pool.
    number_selected : int
        Number of indices to draw.
    rng : numpy.random.Generator
        Random source of the draw.
    **options : object
        Only ``replace : bool, default=True``. True draws with replacement, so an index can
        repeat.

    Returns
    -------
    ndarray of int, shape (number_selected,)
        Zero-based indices in ``[0, number_available)``.

    Raises
    ------
    TypeError
        If ``replace`` is not Boolean or another option is supplied.
    ValueError
        If NumPy rejects the counts, for example more selections than indices without
        replacement.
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
        Number of direction rows.
    dimension : int
        Number of components per direction.
    rng : numpy.random.Generator
        Random source of the draw.
    **options : object
        ``lower : float, default=-1.0`` and ``upper : float, default=1.0``: the finite
        interval endpoints.

    Returns
    -------
    ndarray of shape (number_directions, dimension)
        Unnormalized directions with components in ``[lower, upper)``.

    Raises
    ------
    TypeError
        If an endpoint is not a real number or another option is supplied.
    ValueError
        If an endpoint is not finite or ``lower >= upper``.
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
    """Maximize a scalar acquisition with one bounded SciPy local solve.

    The function minimizes the negative acquisition with :func:`scipy.optimize.minimize` from
    ``initial_design``. It runs no feasibility repair before the solve. It returns the endpoint
    of the solve, not a better point seen on the way, because another point would not match the
    convergence evidence. The callers gain robustness from several independent starts.

    Parameters
    ----------
    acquisition : callable
        Sample-major (one row per design) acquisition to maximize.
    design_space : Box
        Finite lower and upper design bounds.
    initial_design : ndarray of shape (n_dimensions,)
        Finite starting design inside the box.
    constraint : callable or None
        Sample-major residuals constrained to be at or below zero. None means no constraint.
    rng : numpy.random.Generator
        Not used: the solve is deterministic. The optimizer protocol requires it.
    **options : object
        - ``method : str, default="SLSQP"``: SciPy method. With a constraint, it must be
          SLSQP, trust-constr, COBYLA, or COBYQA.
        - ``tol : float or None, default=None``: SciPy tolerance. None uses the SciPy default.
        - ``options : mapping or None, default=None``: SciPy method options.
        - ``batched_gradient : bool, default=False``: True gives each forward-difference
          gradient from one acquisition call, and each constraint Jacobian from one constraint
          call. It requires SLSQP or L-BFGS-B. It is faster but can change the last digits;
          see Notes.

    Returns
    -------
    AcquisitionOptimizationResult
        One design inside the box, its negative acquisition, and the convergence, status, and
        work of the solve. ``predictor_rows`` counts every acquisition row.
        ``optimizer_iterations`` is None and ``status_codes`` is empty when SciPy reports no
        iteration count or status, for example on a box whose lower and upper bounds are equal.

    Raises
    ------
    ValueError
        If the start is not a finite design inside the box. If a constraint comes with a
        method that ignores constraints; this check runs before any acquisition call. If
        ``batched_gradient`` is True with a method other than SLSQP or L-BFGS-B, or with an
        ``eps`` step that does not fit the design dimension. If the acquisition does not return
        one finite value per row, or SciPy returns coordinates or an objective that are not
        finite.
    TypeError
        If an option is unsupported or has the wrong type.

    Notes
    -----
    SciPy ignores a constraint with a method such as L-BFGS-B and only warns. The optimizer
    could then return a design that violates the constraint while the caller believes that it
    holds, so the function rejects this configuration.

    A failed constrained solve can stop outside the bounds. For example, COBYLA maximizing
    ``x`` on ``[0, 1]`` under ``2 - x <= 0`` returns ``x = 1.5``. The function clips such a
    finite endpoint to the nearest box point and evaluates the acquisition there again, so the
    objective describes the returned design. ``predictor_rows`` includes this query. The
    convergence flag and the status still describe the solve, so a failed solve stays
    nonconverged.

    Without ``batched_gradient``, SciPy estimates each gradient and constraint Jacobian by
    forward differences, with one single-row call per moved coordinate. Every call pays the
    fixed cost of one model prediction. With the option, the function builds the moved rows
    with the SciPy step rule (the absolute step ``eps`` and the same bound handling; see
    :func:`~designoptpy.surrogate.active_learning.scipy_uncertainty_optimizer`) and evaluates
    them in one call. SLSQP still requests values alone in its line search, with one row each.
    In a measurement with a fitted Gaussian process (80 training rows, 6 design variables, 10
    starts with SLSQP), the option reduced the time of :func:`sample_limit_optimal_acquisition`
    from 0.59 s to 0.26 s, and of :func:`sample_exploration_optimal_acquisition` from 0.57 s
    to 0.22 s.

    The option is off by default because a batched prediction can round differently from a
    one-row prediction, and a difference quotient amplifies that rounding. The design, the
    iteration count, and a marginal convergence flag can then differ. Also, SciPy removes a
    fixed coordinate (equal bounds) only when it differentiates itself. With the option, that
    coordinate stays in the problem with derivative zero, so the iterates can differ within
    the solver tolerance.
    """

    del rng
    initial_design = _real_numeric_array(initial_design, "initial_design")
    if initial_design.shape != (design_space.dimension,) or not np.all(
        design_space.classify(initial_design[None, :])[0]
    ):
        raise ValueError("initial_design must be a finite in-bounds design vector")
    predictor_rows = 0

    def objective(point: FloatArray) -> float:
        """Return the negative acquisition at one design; raise ValueError unless it is finite."""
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
        """Return the negative acquisition and its forward-difference gradient from one call.

        Parameters
        ----------
        point : ndarray of shape (n_dimensions,)
            Candidate design.

        Returns
        -------
        value : float
            Negative acquisition at the design.
        gradient : ndarray of shape (n_dimensions,)
            Forward-difference gradient of the negative acquisition. A fixed coordinate has
            derivative zero.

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
            """Return the forward-difference Jacobian of the SciPy residual ``-constraint``.

            One constraint call gives the matrix of shape (n_constraints, n_dimensions). A fixed
            coordinate has derivative zero.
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
        Number of design variables ``d``, at least one.

    Returns
    -------
    int
        ``min(1_000_000, floor(53_687_091 / (3 * d + 8)))`` candidates. Up to 15 design
        variables this is 1,000,000; for example, 20 design variables give 789,516.

    Raises
    ------
    TypeError
        If ``n_dimensions`` is not an integer.
    ValueError
        If ``n_dimensions`` is below one, or the rule gives no candidate (more than about
        17.9 million design variables).

    Notes
    -----
    A larger pool resolves the predicted response boundary more finely. Its prediction work
    and memory grow in proportion to the count, so this default favors a thorough search over
    a cheap one. The line-search samplers divide this count by the largest number of predicted
    rows of one ray, so their default has the prediction budget of one default random pool.

    The rule budgets ``3 * d + 8`` doubles per candidate; ``53_687_091`` doubles are 80
    percent of 512 MiB. The random samplers store about ``4 * d + 8`` doubles per candidate
    while they rank the pool. A default pool can therefore use up to one third more memory,
    about 546 MiB at most. Neither estimate includes model or callback workspace. The count is
    a default, not a cap: an explicit count can be larger.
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
    """Return the positive candidate count from the acquisition parameters.

    Parameters
    ----------
    parameters : int, mapping, or None
        Count, or a mapping with ``NumberOfCandidates`` or ``number_of_candidates``. None, or
        a mapping whose count is None, selects
        ``max(1, default_candidate_count(d) // rows_per_candidate)``.
    n_dimensions : int
        Positive design dimension ``d``.
    rows_per_candidate : int, default=1
        Largest number of predicted rows of one candidate at the default settings: one for a
        random pool, more for a ray of a line-search sampler.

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
    """Return the nonnegative exploration factor from the acquisition parameters.

    Parameters
    ----------
    parameters : real scalar, mapping, or None
        Factor, or a mapping with ``ExplorationFactor`` or ``exploration_factor``. None
        selects 0.5. Positive infinity is allowed.

    Returns
    -------
    float
        Nonnegative factor, possibly positive infinity.

    Raises
    ------
    ValueError
        If a mapping has no factor, or the factor is Boolean, not numeric, negative, or NaN.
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
    """Return the scalar limit of one output.

    Parameters
    ----------
    value : real scalar, array_like, or None
        One limit for every output, or one limit per output. None selects ``default``.
    measure_index : int
        Zero-based output index into a vector ``value``.
    default : float
        Limit used when ``value`` is None.

    Returns
    -------
    float
        Selected limit. An infinite limit leaves its side unbounded.

    Raises
    ------
    ValueError
        If ``value`` is not real, has no entry for the output, or the selected limit is NaN.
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
    """Return copies of the training designs and of one response column of a fitted model.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with readable training data.
    design_space : Box
        Proposal box; its dimension must match the training designs.
    measure_index : int
        Zero-based response column.

    Returns
    -------
    designs : ndarray of shape (n_samples, design_space.dimension)
        Independent copy of the finite training designs.
    responses : ndarray of shape (n_samples,)
        Selected finite response column.

    Raises
    ------
    TypeError
        If ``measure_index`` is not an integer.
    ValueError
        If ``measure_index`` is negative, the model has no finite aligned training data, or
        the data do not match the box dimension or have no column ``measure_index``.
    """
    measure_index = validate_integer(measure_index, "measure_index", minimum=0)
    x, y = _model_training_data(model, "model")
    if x.shape[1] != design_space.dimension or measure_index >= y.shape[1]:
        raise ValueError("model training data are incompatible with the sampling request")
    return x, y[:, measure_index]


def _predict_measure(model: RetainedPredictionModel, designs: FloatArray, index: int) -> FloatArray:
    """Return the predicted mean of one output, with the fastest path of :func:`_selected_mean`.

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
        Finite predicted means.

    Raises
    ------
    ValueError
        If the prediction is not one finite row per design, or a selected-output capability
        does not return exactly one column.
    IndexError
        If the model has no output ``index``. The samplers check ``index`` against the
        training responses first, so a consistent model does not raise it.
    """
    return _selected_mean(model, designs, index)


def _grown_training_box(points: FloatArray, design_space: Box, growth_rate: float) -> Box:
    """Return the bounding box of ``points``, clipped to ``design_space`` and then grown in it.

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
        Grown box inside ``design_space``.

    Raises
    ------
    ValueError
        If ``growth_rate`` is negative or not finite.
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
    """Apply the region membership rule of the module docstring to predicted responses.

    Parameters
    ----------
    measure : ndarray
        Predicted response values.
    lower_limit, upper_limit : float or None
        Region limits. At least one must be given.

    Returns
    -------
    ndarray of bool
        Membership by the rule of the module docstring.
    ndarray
        Signed margin to the nearer limit: positive inside, zero on the boundary, negative
        outside. It has the units and the shape of ``measure``.

    Raises
    ------
    ValueError
        If both limits are None or the lower limit exceeds the upper limit.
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
    """Return the normalized distance to the nearer limit.

    The module docstring ("Limit cutoff") defines the normalization.

    Parameters
    ----------
    measure : ndarray of shape (n_candidates,)
        Predicted response values.
    lower, upper : float
        Limits. An infinite limit leaves its side unbounded.

    Returns
    -------
    ndarray of shape (n_candidates,)
        Nonnegative distances without response units.
    """
    factor = float(measure_normalization_factor(measure[:, None], lower, upper)[0])
    return np.minimum(np.abs(lower - measure) / factor, np.abs(measure - upper) / factor)


def _cutoff(margin: FloatArray, minimum: float, maximum: float) -> NDArray[np.bool_]:
    """Return the selection mask of the adaptive cutoff (see the module docstring).

    Parameters
    ----------
    margin : ndarray
        Candidate distances in the units of the tolerances.
    minimum, maximum : float
        Positive finite tolerances, ``minimum <= maximum``.

    Returns
    -------
    ndarray of bool
        Mask with the shape of ``margin`` and at least one True entry. If no finite
        nonnegative margin meets ``maximum``, only the smallest one is selected.

    Raises
    ------
    ValueError
        If the tolerances are invalid or no margin is finite and nonnegative.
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
    """Return the ledger rows that a sampler must not propose, or None when repeats are allowed.

    Parameters
    ----------
    evaluation_ledger : ndarray or None
        Evaluated designs, also rows outside a narrowed box.
    design_space : Box
        Proposal box; it gives the ledger width.
    allow_repeated_evaluations : bool
        True allows repeated designs.

    Returns
    -------
    ndarray or None
        Validated ledger rows, or None when repeats are allowed.

    Raises
    ------
    ValueError
        If ``allow_repeated_evaluations`` is not Boolean or the ledger is malformed.
    """
    if not isinstance(allow_repeated_evaluations, bool):
        raise ValueError("allow_repeated_evaluations must be bool")
    if allow_repeated_evaluations:
        return None
    return _validated_evaluation_ledger(evaluation_ledger, design_space)


def _novel(designs: FloatArray, known: FloatArray | None) -> NDArray[np.bool_]:
    """Mark the first occurrence of each row that is not in ``known``, by exact coordinates.

    Parameters
    ----------
    designs : ndarray of shape (n_designs, n_dimensions)
        Proposed designs.
    known : ndarray of shape (n_known, n_dimensions) or None
        Rows to exclude. None allows repeats, also inside ``designs``.

    Returns
    -------
    ndarray of bool, shape (n_designs,)
        True for each first occurrence of a row not in ``known``. All True when ``known`` is
        None.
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
    """Propose a design near a response limit from a random candidate pool.

    The sampler draws the pool in the grown bounding box of the training designs between the
    limits, or of all training designs when none is between them. It keeps the candidates
    that pass the adaptive cutoff and returns the maximin one (see the module docstring).

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with training data that match ``design_space``.
    design_space : Box
        Proposal box. Training designs can lie outside it.
    measure_index : int
        Zero-based predicted output.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. None leaves that side unbounded.
    acquisition_parameters : int, mapping, or None, default=None
        Positive pool size, or a mapping with ``NumberOfCandidates``. None selects
        :func:`default_candidate_count` of the design dimension.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Pool sampler; it receives the grown box, the count, and the generator.
    sampling_options : mapping or None, default=None
        Keyword options for ``sampling_function``.
    region_growth_rate : float, default=0.1
        Nonnegative finite growth fraction of the training bounding box.
    minimum_tolerance_cutoff, maximum_tolerance_cutoff : float, default=1e-6 and 1e-1
        Positive tolerances of the adaptive cutoff, without response units.
    distance_metric : str, default="euclidean"
        SciPy distance name for the maximin selection.
    distance_options : mapping or None, default=None
        Keyword options for the distance calculation.
    rng : numpy.random.Generator, int, or None, default=None
        Random source. A Generator is used as given; an integer seed or None creates a new
        generator with :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False removes ledger rows and repeats from the pool
        before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row. ``acquisition`` is None because the ranking is a
        distance. ``is_in_requested_region`` and ``used_region_fallback`` are None because a
        limit request defines no region. ``proposed_candidates`` and ``novel_candidates`` are
        always set; zero novel candidates give no design.

    Raises
    ------
    ValueError
        If the candidate count, a limit, a tolerance, the growth rate, the model data, the
        ledger, or the sampler output is invalid. If the lower limit exceeds the upper limit.
        If no candidate has a finite nonnegative distance.
    TypeError
        If ``measure_index`` or the candidate count is not an integer.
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
    """Propose a design in a predicted response region from a random candidate pool.

    The sampler draws the pool in the grown bounding box of the training designs in the
    region, or of all training designs when none is in it. It returns the maximin candidate in
    the region, or the region fallback (see the module docstring).

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with training data that match ``design_space``.
    design_space : Box
        Proposal box. Training designs can lie outside it.
    measure_index : int
        Zero-based predicted output that defines the region.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. At least one must be given. Two limits
        request the closed interval; one limit requests the open exterior beyond it.
    acquisition_parameters : int, mapping, or None, default=None
        Positive pool size, or a mapping with ``NumberOfCandidates``. None selects
        :func:`default_candidate_count` of the design dimension.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Pool sampler; it receives the grown box, the count, and the generator.
    sampling_options : mapping or None, default=None
        Keyword options for ``sampling_function``.
    region_growth_rate : float, default=0.1
        Nonnegative finite growth fraction of the training bounding box.
    distance_metric : str, default="euclidean"
        SciPy distance name for the maximin selection.
    distance_options : mapping or None, default=None
        Keyword options for the distance calculation.
    rng : numpy.random.Generator, int, or None, default=None
        Random source. A Generator is used as given; an integer seed or None creates a new
        generator with :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False removes ledger rows and repeats from the pool
        before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row. ``acquisition`` is None because the ranking is a
        distance. ``is_in_requested_region`` and ``used_region_fallback`` are set when a
        design is returned. Zero novel candidates give no design, no labels, and
        ``used_region_fallback=False``. ``proposed_candidates`` and ``novel_candidates`` are
        always set.

    Raises
    ------
    ValueError
        If both limits are None, or the lower limit exceeds the upper limit. If a limit, the
        candidate count, the growth rate, the model data, the ledger, or the sampler output
        is invalid.
    TypeError
        If ``measure_index`` or the candidate count is not an integer.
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
    """Return the training designs, ray starts, and unit directions of a line-search sampler.

    Starts come from the training rows in the requested region (between the limits for a
    limit search), or from all rows when the region has none. They are clipped into the box.
    Each direction is divided by its largest magnitude before the norm, which avoids overflow
    and underflow for extreme finite components. The default selector draws with replacement,
    so rays often share a start; the distinct start rows let a sampler predict each start once.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with finite paired designs and responses.
    design_space : Box
        Proposal box.
    measure_index : int
        Zero-based response column.
    lower_limit, upper_limit : real scalar, array_like, or None
        Limits. Only exploration allows a None side.
    acquisition_parameters : int, mapping, or None
        Ray count, read like a candidate count. None selects the default count divided by the
        predicted rows of one ray of this search.
    vector_norm : float
        Norm order of the directions, at least one. Positive infinity selects the maximum
        norm.
    selector, direction_sampler : callable
        Selector of start indices and generator of finite nonzero directions.
    selector_options, direction_options : mapping or None
        Keyword options for these callbacks.
    rng : numpy.random.Generator
        Random source passed to both callbacks.
    exploration : bool
        True selects starts with the region membership rule; False selects starts between the
        limits.

    Returns
    -------
    tuple
        ``(training, starts, directions, lower, upper, start_rows, start_of_ray)``: all
        training designs; one clipped start and one unit direction per ray, in new arrays; the
        scalar limits (None for an absent exploration side); the distinct clipped start rows;
        and the start row index of each ray, so that ``starts == start_rows[start_of_ray]``.

    Raises
    ------
    TypeError
        If the ray count is not an integer.
    ValueError
        If the ray count is below one, or the training data, limits, norm order, selected
        indices, or directions are invalid.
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
    """Propose a design near a response limit with line searches along random rays.

    The sampler searches both directions of each ray for a change between inside and outside
    the limits. Each search gives one endpoint. The sampler keeps the endpoints that pass the
    adaptive cutoff and returns the maximin one (see the module docstring). Both searches
    share the starts, so each distinct start is predicted once.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with training data that match ``design_space``.
    design_space : Box
        Proposal box. Training designs can lie outside it.
    measure_index : int
        Zero-based predicted output.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. None leaves that side unbounded.
    acquisition_parameters : int, mapping, or None, default=None
        Number of rays (start and direction pairs), or a mapping with ``NumberOfCandidates``.
        None selects ``max(1, default_candidate_count(d) // 85)`` rays: 11,764 up to 15
        design variables. One ray predicts at most 85 rows at the default 20 iterations (its
        start, 41 probes in each direction, and its two final endpoints), so the default has
        the prediction budget of one default random pool. More rays give more endpoints for
        the maximin choice; the work grows in proportion.
    vector_norm : float, default=2.0
        Norm order of the directions, at least one.
    max_line_search_iterations : int, default=20
        Positive iteration limit of each ray search.
    initial_point_selector : InitialPointSelector, default=random_initial_point_selector
        Selector of training-row indices as ray starts. The default draws with replacement.
    initial_point_selection_options : mapping or None, default=None
        Keyword options for ``initial_point_selector``. With the default selector,
        ``{"replace": False}`` gives distinct starts when enough training rows exist.
    direction_sampling_function : DirectionSamplingFunction, default=uniform_direction_sampler
        Generator of one direction per ray.
    direction_sampling_options : mapping or None, default=None
        Keyword options for ``direction_sampling_function``.
    minimum_tolerance_cutoff, maximum_tolerance_cutoff : float, default=1e-6 and 1e-1
        Positive tolerances of the adaptive cutoff, without response units.
    distance_metric : str, default="euclidean"
        SciPy distance name for the maximin selection.
    distance_options : mapping or None, default=None
        Keyword options for the distance calculation.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the starts and directions. A Generator is used as given; an integer
        seed or None creates a new generator with :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False removes ledger rows and repeats from the
        endpoints before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row. ``acquisition`` is None because the ranking is a
        distance. ``is_in_requested_region`` and ``used_region_fallback`` are None because a
        limit request defines no region.

    Raises
    ------
    ValueError
        If the ray count, a limit, the norm order, a tolerance, the model data, the ledger,
        the selected indices, or the directions are invalid. If no endpoint has a finite
        nonnegative distance.
    TypeError
        If ``measure_index`` or the ray count is not an integer.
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
        """Return True where the predicted response lies between both limits."""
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
    """Propose a design in a predicted response region from random points on region chords.

    The sampler searches both directions of each ray for the boundary of the region. It draws
    one uniform random point on the chord between the two endpoints, and returns the maximin
    chord point in the region or the region fallback (see the module docstring). Both searches
    share the starts, so each distinct start is predicted once.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with training data that match ``design_space``.
    design_space : Box
        Proposal box. Training designs can lie outside it.
    measure_index : int
        Zero-based predicted output that defines the region.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. At least one must be given. Two limits
        request the closed interval; one limit requests the open exterior beyond it.
    acquisition_parameters : int, mapping, or None, default=None
        Number of rays (start and direction pairs), or a mapping with ``NumberOfCandidates``.
        None selects ``max(1, default_candidate_count(d) // 84)`` rays: 11,904 up to 15
        design variables. One ray predicts at most 84 rows at the default 20 iterations (its
        start, 41 probes in each direction, and its chord point), so the default has the
        prediction budget of one default random pool. More rays give more chord points for the
        maximin choice; the work grows in proportion.
    vector_norm : float, default=2.0
        Norm order of the directions, at least one.
    max_line_search_iterations : int, default=20
        Positive iteration limit of each ray search.
    initial_point_selector : InitialPointSelector, default=random_initial_point_selector
        Selector of training-row indices as ray starts. The default draws with replacement.
    initial_point_selection_options : mapping or None, default=None
        Keyword options for ``initial_point_selector``. With the default selector,
        ``{"replace": False}`` gives distinct starts when enough training rows exist.
    direction_sampling_function : DirectionSamplingFunction, default=uniform_direction_sampler
        Generator of one direction per ray.
    direction_sampling_options : mapping or None, default=None
        Keyword options for ``direction_sampling_function``.
    distance_metric : str, default="euclidean"
        SciPy distance name for the maximin selection.
    distance_options : mapping or None, default=None
        Keyword options for the distance calculation.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the starts, the directions, and the chord points. A Generator is
        used as given; an integer seed or None creates a new generator with
        :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False removes ledger rows and repeats from the chord
        points before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row. ``acquisition`` is None because the ranking is a
        distance. ``is_in_requested_region`` and ``used_region_fallback`` are set when a
        design is returned. No remaining chord point gives no design, no labels, and
        ``used_region_fallback=False``.

    Raises
    ------
    ValueError
        If both limits are None, or the lower limit exceeds the upper limit. If the ray count,
        a limit, the norm order, the model data, the ledger, the selected indices, or the
        directions are invalid. If a chord point is not finite, which can occur only for a box
        face near the float64 limit.
    TypeError
        If ``measure_index`` or the ray count is not an integer.

    Notes
    -----
    A chord point with the fraction ``t`` in ``[0, 1)`` is the weighted sum
    ``(1 - t) * first + t * second``. Each term is at most the larger endpoint magnitude, so
    the sum cannot overflow before its final rounding. The equal form
    ``first + t * (second - first)`` can overflow in the difference: on the box
    ``[-1e308, 1e308]`` the difference is ``-2e308``, outside the float64 range.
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
        """Return True where the predicted response is in the requested region."""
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
    """Return the acquisition prediction of one output, with latent uncertainty when available.

    The function uses :func:`_acquisition_prediction`. A model with ``predict_latent_selected``
    computes only the requested output; other models predict every output, and the function
    keeps the requested column. The result keeps the uncertainty kind, so an acquisition
    function can check which uncertainty it receives.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model.
    designs : ndarray of shape (n_candidates, n_dimensions)
        Candidate designs.
    measure_index : int
        Zero-based response column.

    Returns
    -------
    Prediction
        One mean column and its uncertainty column, or None when the model gives no
        uncertainty.

    Raises
    ------
    ValueError
        If the prediction rows do not match the designs or the output is missing.
    IndexError
        If a model with ``predict_latent_selected`` has no output ``measure_index``. The
        samplers check the index against the training responses first, so a consistent model
        does not raise it.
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
    """Return True for a built-in GP whose predictions are deterministic, also when wrapped.

    Parameters
    ----------
    model : RetainedPredictionModel
        Model that a sampler received.

    Returns
    -------
    bool
        True when ``model`` is exactly a :class:`GaussianProcessSurrogate`, or exactly the
        ``AcquisitionModel`` wrapper of ``train_top_down`` around one, and every fitted output
        uses a native kernel and a native basis.

    Notes
    -----
    A built-in Gaussian process (GP) with native families is deterministic, and its latent and
    response means are equal: the uncertainty kind changes only the variance. A sampler can
    then read the mean of a constraint from the latent prediction of the objective at the same
    design. Subclasses can override the prediction methods, so they are excluded. A callable
    kernel or basis is caller code, which can give other values for equal designs, so it is
    excluded too. The wrapper class is imported at call time because ``top_down`` imports this
    module.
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
    """Refine every trial start and return the novel endpoints with their objectives.

    When repeats are not allowed, the start of a trial replaces its endpoint by the rule in
    :class:`CandidateSelection`. The function then removes the rows that remain known or
    repeated.

    Parameters
    ----------
    optimizer : InternalAcquisitionOptimizer
        Bounded optimizer, called once per start.
    acquisition : callable
        Score to maximize.
    constraint : callable or None
        Residuals constrained to be at or below zero, or None.
    design_space : Box
        Bounds of every endpoint.
    starts : ndarray of shape (n_trials, n_dimensions)
        Validated trial starts.
    generator : numpy.random.Generator
        Random source passed to the optimizer.
    optimizer_options : mapping or None
        Keyword options for every optimizer call.
    nonconvergence : {"use_candidate", "error"}
        Policy for a reported nonconvergence.
    known : ndarray or None
        Rows to exclude, from :func:`_excluded_rows`.

    Returns
    -------
    designs : ndarray of shape (n_novel, n_dimensions)
        Novel endpoints in trial order.
    objective : ndarray of shape (n_novel,)
        Negative acquisition of each design.
    optimizer_result : AcquisitionOptimizationResult
        All endpoints in trial order, before the novelty step, with the combined evidence.
        ``converged`` is True only when every trial reported convergence, False when any trial
        reported nonconvergence, and None otherwise. Query rows and iterations are sums, or
        None when any trial did not report them. Status codes are concatenated in trial order.
    trial_results : tuple of AcquisitionOptimizationResult
        One record per trial, in trial order, with the endpoint before the start replacement.
    used_start_fallback : ndarray of bool, shape (n_trials,)
        True where the start replaced the endpoint. All False when ``known`` is None.

    Raises
    ------
    ValueError
        If an optimizer result is not one finite in-box design with a finite scalar objective.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.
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
        """Return the sum of the per-trial counts, or None if any trial did not report its count."""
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
    acquisition_function: OptimalSamplingAcquisition = gaussian_straddle_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Propose a design near a response limit by maximizing a limit acquisition.

    The sampler draws ``batch_trial_size`` random starts in ``design_space``, refines each one
    with ``optimizer``, and returns the endpoint with the largest acquisition.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted probabilistic model with training data that match ``design_space``.
    design_space : Box
        Box of the starts and of the optimization.
    measure_index : int
        Zero-based predicted output.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. None leaves that side unbounded.
    acquisition_parameters : float, mapping, or None, default=None
        Nonnegative exploration factor, or a mapping with ``ExplorationFactor``. None selects
        0.5. With the default acquisition, 0.5 weights the predictive standard deviation by
        one half against the distance to the nearer limit. Positive infinity selects the
        uncertainty alone.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Start sampler; it receives ``design_space``.
    sampling_options : mapping or None, default=None
        Keyword options for ``sampling_function``.
    batch_trial_size : int, default=10
        Positive number of independently optimized starts.
    acquisition_function : OptimalSamplingAcquisition, default=gaussian_straddle_acquisition
        Score of the predictions relative to both limits.
    acquisition_options : mapping or None, default=None
        Keyword options for ``acquisition_function``.
    optimizer : InternalAcquisitionOptimizer, default=scipy_internal_acquisition_optimizer
        Bounded optimizer, called once per start.
    optimizer_options : mapping or None, default=None
        Keyword options for ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` is faster; see
        :func:`scipy_internal_acquisition_optimizer` for its rounding tradeoff.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        ``"use_candidate"`` accepts a finite in-box endpoint after a reported nonconvergence;
        ``"error"`` raises RuntimeError. An optimizer that returns only a design and an
        objective reports no convergence, so its endpoints are always accepted. Configuration
        and callback errors propagate under either policy.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the starts and of a stochastic optimizer. A Generator is used as
        given; an integer seed or None creates a new generator with
        :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False applies the start replacement (see
        :class:`~designoptpy.surrogate.acquisition.CandidateSelection`) and removes ledger
        rows and repeats from the endpoints before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row, and ``acquisition`` holds its acquisition value.
        ``optimizer_result``, ``trial_results``, and ``used_start_fallback`` are set, also
        when no design is returned. ``is_in_requested_region`` and ``used_region_fallback``
        are None because a limit request defines no region.

    Raises
    ------
    ValueError
        If the exploration factor, a limit, the trial count, the model data, the ledger, the
        sampler output, the acquisition values, or an optimizer result is invalid. If the
        lower limit exceeds the upper limit.
    TypeError
        If ``measure_index`` or ``batch_trial_size`` is not an integer, or an optimizer option
        is unsupported.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.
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
        """Return the limit acquisition of the selected output for each design."""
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
    acquisition_function: OptimalSamplingAcquisition = gaussian_straddle_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | int | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> CandidateSelection:
    """Propose a design in a predicted response region by maximizing predictive uncertainty.

    The sampler draws ``batch_trial_size`` random starts in ``design_space`` and refines each
    one with ``optimizer`` under the closed region constraint. It checks each endpoint with the
    region membership rule. It returns the endpoint in the region with the largest uncertainty.
    If no endpoint is in the region, it returns the endpoint with the largest uncertainty and
    reports the region fallback (see the module docstring).

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted probabilistic model with training data that match ``design_space``.
    design_space : Box
        Box of the starts and of the optimization.
    measure_index : int
        Zero-based predicted output that defines the uncertainty and the region.
    lower_limit, upper_limit : array_like or None
        One limit for every output, or one per output. At least one must be given. Two limits
        request the closed interval; one limit requests the open exterior beyond it.
    acquisition_parameters : object, default=None
        Not used. It keeps the signature of the other samplers.
    sampling_function : BoxSamplingFunction, default=uniform_design_box_sampler
        Start sampler; it receives ``design_space``.
    sampling_options : mapping or None, default=None
        Keyword options for ``sampling_function``.
    batch_trial_size : int, default=10
        Positive number of independently optimized starts.
    acquisition_function : OptimalSamplingAcquisition, default=gaussian_straddle_acquisition
        Called with infinite limits and an infinite exploration factor, so that it returns the
        predictive uncertainty alone.
    acquisition_options : mapping or None, default=None
        Keyword options for ``acquisition_function``.
    optimizer : InternalAcquisitionOptimizer, default=scipy_internal_acquisition_optimizer
        Constrained optimizer, called once per start.
    optimizer_options : mapping or None, default=None
        Keyword options for ``optimizer``. For the default optimizer,
        ``{"batched_gradient": True}`` is faster; see
        :func:`scipy_internal_acquisition_optimizer` for its rounding tradeoff.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        ``"use_candidate"`` accepts a finite in-box endpoint after a reported nonconvergence;
        ``"error"`` raises RuntimeError. An optimizer that returns only a design and an
        objective reports no convergence, so its endpoints are always accepted. Configuration
        and callback errors propagate under either policy.
    rng : numpy.random.Generator, int, or None, default=None
        Random source of the starts and of a stochastic optimizer. A Generator is used as
        given; an integer seed or None creates a new generator with
        :func:`numpy.random.default_rng`.
    evaluation_ledger : ndarray or None, default=None
        Evaluated designs of a learning workflow.
    allow_repeated_evaluations : bool, default=True
        True allows repeated designs. False applies the start replacement (see
        :class:`~designoptpy.surrogate.acquisition.CandidateSelection`) and removes ledger
        rows and repeats from the endpoints before ranking.

    Returns
    -------
    CandidateSelection
        ``designs`` has zero or one row, and ``acquisition`` holds its predictive uncertainty.
        ``is_in_requested_region`` and ``used_region_fallback`` are set when a design is
        returned. ``optimizer_result``, ``trial_results``, and ``used_start_fallback`` are
        always set. No remaining endpoint gives no design, no labels, and
        ``used_region_fallback=False``.

    Raises
    ------
    ValueError
        If both limits are None; this check runs before any sampling or prediction. If the
        lower limit exceeds the upper limit. If a limit, the trial count, the model data, the
        ledger, the sampler output, the acquisition values, or an optimizer result is invalid.
        If the optimizer method ignores constraints.
    TypeError
        If ``measure_index`` or ``batch_trial_size`` is not an integer, or an optimizer option
        is unsupported.
    RuntimeError
        If ``nonconvergence="error"`` rejects a reported nonconvergence.

    Notes
    -----
    For the built-in Gaussian process (GP) with native kernels and bases, also inside the
    ``train_top_down`` acquisition wrapper, the objective, the constraint, and the region check
    share one prediction per design. A small memo, keyed by the exact design bits, keeps the
    latest predictions of one optimizer iteration. This GP is deterministic and its latent and
    response means are equal, so the shared mean equals a separate prediction. Other models
    keep separate predictions, because their two means or repeated calls can differ.
    ``predictor_rows`` still counts every objective query.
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
        """Return the latent prediction of the selected output.

        For the built-in GP, a batch with the same shape and bits as a recent query returns the
        stored prediction.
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
        """Return the predicted mean of the selected output.

        For the built-in GP, the mean comes from the shared latent prediction.
        """
        if shared:
            return prediction_of(designs).mean[:, 0]
        return _predict_measure(model, designs, measure_index)

    def acquisition(designs: FloatArray) -> FloatArray:
        """Return the predictive uncertainty of the selected output for each design."""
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
        """Return the closed region residuals: at or below zero in the region or on its boundary."""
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
