"""Select active-learning candidates near response limits or within predicted regions.

Use random pools, bounded line searches, or acquisition optimization.
Maximin selection prefers the candidate farthest from its nearest observed design.
The default ResourceBudgetPolicy limits known candidate arrays to 2,000,000 rows
and 512 mebibytes (MiB) of estimated simultaneous storage.
These checks exclude arbitrary optimizer and pairwise-distance implementation workspace.

An acquisition function assigns each design a score for choosing the next expensive
evaluation.
A ray starts at a design and extends in one direction; a chord joins two endpoints of a
regional line segment.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from designopt.core import measure_normalization_factor, measure_to_deficit
from designopt.core.arrays import FloatArray, IntArray
from designopt.core.geometry import Box, region_limit_line_search, select_max_distance
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.acquisition import (
    AcquisitionOptimizationResult,
    accepted_optimizer_designs,
)
from designopt.surrogate.active_learning import (
    gaussian_misclassification_acquisition,
    uniform_design_box_sampler,
)
from designopt.surrogate.learning_boundaries import (
    BoxSamplingFunction,
    _existing_rows,
    _validate_box_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.model_protocols import (
    Prediction,
    RetainedPredictionModel,
    _acquisition_prediction,
    _real_numeric_array,
    validate_prediction_batch,
)

type ScalarAcquisition = Callable[[FloatArray], FloatArray]
type ConstraintFunction = Callable[[FloatArray], FloatArray]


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
        options : object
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
        options : object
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
        options : object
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
        options : object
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
        Selected zero-based indices, potentially repeated.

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
        Unnormalized sampled directions.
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
        Optional SciPy ``method``, ``tol``, and nested ``options`` mapping.

    Returns
    -------
    AcquisitionOptimizationResult
        Useful bounded coordinates and negative acquisition with independent
        convergence/status and actual query/iteration work.

    Notes
    -----
    Acquisition is a score maximized to choose the next evaluation. Negating it allows
    use of a minimization algorithm.
    A callable is a function or object supporting a function call. Convergence means the
    optimizer met its numerical convergence criteria. An iteration limit alone does
    not establish convergence.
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
        """
        nonlocal predictor_rows
        predictor_rows += 1
        value = _real_numeric_array(acquisition(point[None, :]), "acquisition")
        if value.size != 1 or not np.all(np.isfinite(value)):
            raise ValueError("acquisition must return one finite value per candidate")
        return -float(value.reshape(-1)[0])

    constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:
        constraints = (
            {
                "type": "ineq",
                "fun": lambda point: (
                    -_real_numeric_array(
                        constraint(np.asarray(point, dtype=float)[None, :]), "constraint"
                    ).reshape(-1)
                ),
            },
        )
    method = str(options.pop("method", "SLSQP"))
    tolerance = options.pop("tol", None)
    minimize_options = options.pop("options", None)
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"scipy_internal_acquisition_optimizer got unsupported options: {names}")
    if tolerance is not None and not isinstance(tolerance, (int, float)):
        raise TypeError("optimizer option 'tol' must be numeric")
    if minimize_options is not None and not isinstance(minimize_options, Mapping):
        raise TypeError("optimizer option 'options' must be a mapping")
    result = minimize(
        objective,
        initial_design,
        method=method,
        bounds=list(zip(design_space.lower, design_space.upper, strict=True)),
        constraints=constraints,
        tol=None if tolerance is None else float(tolerance),
        options=None if minimize_options is None else dict(minimize_options),
    )
    point = _real_numeric_array(result.x, "x")
    if point.shape != initial_design.shape or not np.all(np.isfinite(point)):
        raise ValueError("optimizer returned invalid design coordinates")
    if not bool(design_space.classify(point[None, :])[0][0]) or not np.isfinite(result.fun):
        raise ValueError("optimizer returned an out-of-domain design or nonfinite objective")
    return AcquisitionOptimizationResult(
        point[None, :],
        np.array([result.fun]),
        bool(result.success),
        "converged" if result.success else "nonconvergence",
        predictor_rows,
        int(result.nit),
        (int(result.status),),
    )


def _positive_integer(value: object, name: str) -> int:
    """Validate a positive non-Boolean integer sampling option."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _candidate_count(
    parameters: object, resource_policy: ResourceBudgetPolicy | None = None
) -> int:
    """Resolve the requested positive number of candidate designs from acquisition options."""
    value = parameters
    if isinstance(parameters, Mapping):
        for name in ("NumberOfCandidates", "number_of_candidates"):
            if name in parameters:
                value = parameters[name]
                break
        else:
            raise ValueError("acquisition_parameters must contain NumberOfCandidates")
    count = _positive_integer(value, "NumberOfCandidates")
    (resource_policy or ResourceBudgetPolicy()).require_at_most(
        count, "maximum_samples", "regional candidate pool"
    )
    return count


def _exploration_factor(parameters: object) -> float:
    """Extract a nonnegative uncertainty-expansion factor, including positive infinity.

    Parameters
    ----------
    parameters : real scalar or mapping
        Factor, or options containing ``ExplorationFactor`` or ``exploration_factor``.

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
    """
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


def _limit(value: object, measure_index: int, default: float) -> float:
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
        If supplied values are not real, contain NaN at the selected output,
        or do not contain the requested output.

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
    """Read compatible finite retained training designs and measures from a surrogate."""
    if isinstance(measure_index, bool) or not isinstance(measure_index, int) or measure_index < 0:
        raise ValueError("measure_index must be a nonnegative integer")
    designs = model.design_samples
    measures = model.measures
    if designs is None or measures is None:
        raise ValueError("model must contain fitted training data")
    x = _real_numeric_array(designs, "model training designs")
    y = _real_numeric_array(measures, "model training measures")
    if y.ndim == 1:
        y = y[:, None]
    if (
        x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] != design_space.dimension
        or y.ndim != 2
        or y.shape[0] != x.shape[0]
        or measure_index >= y.shape[1]
        or np.any(~np.isfinite(x))
        or np.any(~np.isfinite(y))
    ):
        raise ValueError("model training data are incompatible with the sampling request")
    return x, y[:, measure_index]


def _sample(
    sampler: BoxSamplingFunction,
    box: Box,
    count: int,
    rng: np.random.Generator,
    options: Mapping[str, object] | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> FloatArray:
    """Bound known storage, then draw and validate a finite candidate batch."""
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(count, "maximum_samples", "regional candidate/start pool")
    policy.estimate_allocation(
        count, 4 * box.dimension + 8, operation="regional candidate/start arrays"
    )
    return _validate_box_sample(
        sampler(box, count, rng, **dict(options or {})),
        box,
        expected_rows=count,
    )


def _predict_measure(model: RetainedPredictionModel, designs: FloatArray, index: int) -> FloatArray:
    """Return one selected column of predicted mean responses."""
    prediction = validate_prediction_batch(model.predict(designs), designs.shape[0]).mean
    if prediction.shape[0] != designs.shape[0] or index >= prediction.shape[1]:
        raise ValueError("model prediction does not contain the requested measure")
    return prediction[:, index]


def _grown_training_box(points: FloatArray, design_space: Box, growth_rate: float) -> Box:
    """Project training-region bounds into the proposal box before configured growth.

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
        Inclusive membership between two limits. With only an upper limit, select
        values strictly above it. With only a lower limit, select values below it.
    ndarray
        Positive interior distance, zero at the boundary, and negative exterior distance.
        Distances have the same units and shape as ``measure``.

    Raises
    ------
    ValueError
        If both limits are missing or the lower limit exceeds the upper limit.

    Notes
    -----
    Two limits define an interval; its nearer boundary sets the signed margin.
    A single limit defines the corresponding exterior region used for exploration.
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
    Use a positive finite limit span first.
    If that scale is unusable, try absolute upper limit, then absolute lower limit, then one.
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
        If no margin meets the maximum cutoff, select the smallest valid margin.

    Raises
    ------
    ValueError
        If cutoff bounds are invalid or no finite nonnegative margin exists.

    Notes
    -----
    Begin at the minimum cutoff and increase it tenfold until a candidate qualifies.
    Stop at the maximum cutoff. The nearest valid candidate supplies a final fallback.
    This preserves a useful proposal when a sampled pool misses a narrow boundary region.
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


def _candidate_eligibility(
    designs: FloatArray,
    design_space: Box,
    evaluation_ledger: FloatArray | None,
    allow_repeated_evaluations: bool,
) -> NDArray[np.bool_]:
    """Identify novel candidate rows when a workflow disables repeated evaluations.

    Parameters
    ----------
    designs : ndarray of shape (n_candidates, n_dimensions)
        Validated candidate coordinates.
    design_space : Box
        Proposal domain; supplies the ledger coordinate width.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates, including rows outside a narrowed box.
    allow_repeated_evaluations : bool
        True retains the standalone sampler's existing repeated-design behavior.

    Returns
    -------
    ndarray of bool, shape (n_candidates,)
        Eligible rows. Exact coordinate matching excludes known rows before ranking.

    Raises
    ------
    ValueError
        If the ledger is malformed or the repetition control is not Boolean.
    """
    if not isinstance(allow_repeated_evaluations, bool):
        raise ValueError("allow_repeated_evaluations must be bool")
    if allow_repeated_evaluations:
        return np.ones(designs.shape[0], dtype=bool)
    known = _validated_evaluation_ledger(evaluation_ledger, design_space)
    return ~_existing_rows(designs, known)


def sample_limit_random(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    region_growth_rate: float = 0.1,
    minimum_tolerance_cutoff: float = 1e-6,
    maximum_tolerance_cutoff: float = 1e-1,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
    acquisition_parameters : int or mapping
        Positive candidate count or mapping containing ``NumberOfCandidates``.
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
    rng : numpy.random.Generator, optional
        Generator controlling candidate sampling.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Candidate farthest from retained training points among those passing the adaptive cutoff.
        If none meets the maximum cutoff, return the valid candidate nearest a response boundary.

    Notes
    -----
    Grow and clip the training box, predict a candidate pool, and retain designs near
    either requested limit. Apply the adaptive cutoff, then maximize distance to the nearest
    training design.

    Divide absolute predicted-response distance to the nearer limit by
    ``measure_normalization_factor``. Cutoff values therefore have no response units.
    The divisor first uses a positive finite limit span.
    If that scale is unusable, try absolute upper limit, then absolute lower limit, then one.
    Observation-based normalization is disabled for this calculation.
    Start at ``minimum_tolerance_cutoff``.
    If no candidate qualifies, increase the threshold tenfold, without exceeding
    ``maximum_tolerance_cutoff``. If none meets that maximum, select the nearest valid candidate.
    The maximum bounds threshold expansion. It does not bound the returned candidate's distance.
    This fallback preserves a proposal when the candidate pool misses a narrow boundary region.

    The first output index is zero. Maximin chooses the candidate farthest from its
    nearest training design.
    A mapping stores option names and values.
    Tolerance sets the initial preference for closeness to a boundary.
    Clipping restricts the grown box to the design space by replacing bounds beyond its coordinate
    intervals.
    """

    count = _candidate_count(acquisition_parameters, resource_policy)
    lower = _limit(lower_limit, measure_index, -np.inf)
    upper = _limit(upper_limit, measure_index, np.inf)
    if lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    training, training_measure = _training(model, design_space, measure_index)
    good = (training_measure >= lower) & (training_measure <= upper)
    region_points = training[good] if np.any(good) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng() if rng is None else rng
    candidates = _sample(
        sampling_function, region, count, generator, sampling_options, resource_policy
    )
    candidates = candidates[
        _candidate_eligibility(
            candidates, design_space, evaluation_ledger, allow_repeated_evaluations
        )
    ]
    if not candidates.shape[0]:
        return candidates.copy()
    margin = _margin_to_limits(_predict_measure(model, candidates, measure_index), lower, upper)
    selected = candidates[_cutoff(margin, minimum_tolerance_cutoff, maximum_tolerance_cutoff)]
    index = select_max_distance(
        training,
        selected,
        1,
        metric=distance_metric,
        distance_options=distance_options,
    )[0]
    return selected[index : index + 1].copy()


def sample_exploration_random(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    region_growth_rate: float = 0.1,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
        If both are supplied, target the interval, including both boundaries.
        If only upper is supplied, target predictions strictly above it.
        If only lower is supplied, target predictions strictly below it.
    acquisition_parameters : int or mapping
        Positive candidate count or mapping containing ``NumberOfCandidates``.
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
    rng : numpy.random.Generator, optional
        Generator controlling sampling.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Maximin in-region candidate, or the candidate closest to the region.

    Notes
    -----
    If training observations belong to the region, grow their design bounding box.
    If none belong, grow the bounding box of all training observations.
    Classify candidate predictions against the requested region.
    If eligible candidates belong, choose the largest nearest-training distance among them.
    If none belong, choose the candidate with the smallest predicted-response distance to the
    region.
    This fallback can return a one-sided boundary point, which is outside the strict region.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    The first output index is zero. Maximin chooses the candidate farthest from its
    nearest training design.
    A mapping stores option names and their values. The region is defined by predicted
    responses, not confirmed new observations.
    """

    count = _candidate_count(acquisition_parameters, resource_policy)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    training, training_measure = _training(model, design_space, measure_index)
    in_region, _ = _region_membership_and_margin(training_measure, lower, upper)
    region_points = training[in_region] if np.any(in_region) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng() if rng is None else rng
    candidates = _sample(
        sampling_function, region, count, generator, sampling_options, resource_policy
    )
    candidates = candidates[
        _candidate_eligibility(
            candidates, design_space, evaluation_ledger, allow_repeated_evaluations
        )
    ]
    if not candidates.shape[0]:
        return candidates.copy()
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
        return valid_candidates[selected : selected + 1].copy()
    selected = int(np.argmax(margin))
    return candidates[selected : selected + 1].copy()


def _line_inputs(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
    vector_norm: float,
    selector: InitialPointSelector,
    selector_options: Mapping[str, object] | None,
    direction_sampler: DirectionSamplingFunction,
    direction_options: Mapping[str, object] | None,
    rng: np.random.Generator,
    *,
    exploration: bool,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, float | None, float | None]:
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
    acquisition_parameters : real scalar or mapping
        Requested number of rays, read from the candidate-count option.
    vector_norm : float
        Direction norm order, at least one. Positive infinity selects the maximum norm.
    selector, direction_sampler : callable
        Collaborators that select training indices and provide finite nonzero directions.
    selector_options, direction_options : mapping or None
        Keyword options for the corresponding collaborators.
    rng : numpy.random.Generator
        Generator passed to both collaborators.
    exploration : bool
        Select the requested response region when true; select feasible training rows otherwise.
    resource_policy : ResourceBudgetPolicy or None
        Candidate and known-array allocation caps.

    Returns
    -------
    tuple
        Training designs, clipped starts, unit directions, and selected scalar limits.
        Design arrays have one row per design and one column per coordinate.
        Training designs retain all observations; starts and directions have one row per ray.

    Raises
    ------
    ValueError
        If training data, limits, norm order, selected indices, or directions are invalid.
    OverflowError
        If the requested candidate count or estimated arrays exceed their resource cap.

    Notes
    -----
    Prefer training rows in the requested response region; use all rows when it is empty.
    Divide each direction by its largest magnitude before applying the requested norm.
    This preserves the ray while avoiding overflow and underflow from finite scale extremes.
    New direction arrays preserve buffers owned by the sampling collaborator.
    """
    count = _candidate_count(acquisition_parameters, resource_policy)
    (resource_policy or ResourceBudgetPolicy()).estimate_allocation(
        count, 12 * design_space.dimension + 8, operation="regional line-search arrays"
    )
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
    starts = np.clip(starts_available[selected_indices], design_space.lower, design_space.upper)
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
    return training, starts, scaled / norms[:, None], lower, upper


def sample_limit_line_search(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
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
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
    acquisition_parameters : int or mapping
        Number of start/direction pairs.
    vector_norm : float
        Norm used to normalize sampled directions; at least one.
    max_line_search_iterations : int
        Iteration limit for each regional ray search.
    initial_point_selector : InitialPointSelector, optional
        Callback choosing training-row indices as ray starts. The default samples with replacement.
        Repeated indices are permitted; selected starts are projected into the proposal box.
    initial_point_selection_options : mapping, optional
        Keyword settings forwarded to ``initial_point_selector``. Set ``replace=False``
        with the default selector for distinct indices when enough training rows are available.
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
    rng : numpy.random.Generator, optional
        Generator controlling start and direction choices.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Candidate maximizing distance from training designs among those passing the adaptive cutoff.
        If none meets the maximum cutoff, return the valid candidate nearest a response boundary.

    Notes
    -----
    Choose starts and normalized directions, search both rays for response-limit
    crossings, and select a candidate passing the cutoff, farthest from its nearest training design.

    Divide absolute predicted-response distance to the nearer limit by
    ``measure_normalization_factor``. Cutoff values therefore have no response units.
    The divisor first uses a positive finite limit span.
    If that scale is unusable, try absolute upper limit, then absolute lower limit, then one.
    Observation-based normalization is disabled for this calculation.
    Start at ``minimum_tolerance_cutoff``.
    If no candidate qualifies, increase the threshold tenfold, without exceeding
    ``maximum_tolerance_cutoff``. If none meets that maximum, select the nearest valid candidate.
    The maximum bounds threshold expansion. It does not bound the returned candidate's distance.
    This fallback preserves a proposal when the candidate pool misses a narrow boundary region.

    Project selected training starts into the proposal box without changing observations.
    A ray extends from this bounded start along one normalized direction.
    Maximin chooses the candidate farthest from its nearest training design. The first
    output index is zero.
    A mapping stores option names and their values.
    """

    generator = np.random.default_rng() if rng is None else rng
    training, starts, directions, lower, upper = _line_inputs(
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
        resource_policy=resource_policy,
    )
    assert lower is not None and upper is not None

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

    positive, _ = region_limit_line_search(
        criterion,
        starts,
        directions,
        design_space,
        max_iterations=max_line_search_iterations,
    )
    negative, _ = region_limit_line_search(
        criterion,
        starts,
        -directions,
        design_space,
        max_iterations=max_line_search_iterations,
    )
    candidates = np.vstack(
        (starts + positive[:, None] * directions, starts + negative[:, None] * -directions)
    )
    candidates = candidates[
        _candidate_eligibility(
            candidates, design_space, evaluation_ledger, allow_repeated_evaluations
        )
    ]
    if not candidates.shape[0]:
        return candidates.copy()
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
    return selected_candidates[selected : selected + 1].copy()


def sample_exploration_line_search(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
    *,
    vector_norm: float = 2.0,
    max_line_search_iterations: int = 20,
    initial_point_selector: InitialPointSelector = random_initial_point_selector,
    initial_point_selection_options: Mapping[str, object] | None = None,
    direction_sampling_function: DirectionSamplingFunction = uniform_direction_sampler,
    direction_sampling_options: Mapping[str, object] | None = None,
    distance_metric: str = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
        If both are supplied, target the interval, including both boundaries.
        If only upper is supplied, target predictions strictly above it.
        If only lower is supplied, target predictions strictly below it.
    acquisition_parameters : int or mapping
        Number of start/direction pairs.
    vector_norm : float, default=2.0
        Norm used to normalize sampled directions; must be at least one.
    max_line_search_iterations : int, default=20
        Positive iteration limit for each regional ray search.
    initial_point_selector : InitialPointSelector, optional
        Callback choosing training-row indices as ray starts. The default samples with replacement.
        Repeated indices are permitted; selected starts are projected into the proposal box.
    initial_point_selection_options : mapping, optional
        Keyword settings forwarded to ``initial_point_selector``. Set ``replace=False``
        with the default selector for distinct indices when enough training rows are available.
    direction_sampling_function : DirectionSamplingFunction, optional
        Callback generating one direction vector per selected start.
    direction_sampling_options : mapping, optional
        Keyword settings forwarded to ``direction_sampling_function``.
    distance_metric : str, default="euclidean"
        SciPy distance name used for the final maximin selection.
    distance_options : mapping, optional
        Metric-specific settings forwarded to the distance calculation.
    rng : numpy.random.Generator, optional
        Generator controlling random choices and chord interpolation.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Maximin in-region chord point, or the point closest to the region.

    Notes
    -----
    If training observations belong to the region, choose ray starts from those observations.
    If none belong, choose starts from all training observations.
    Find predicted-region chord endpoints along sampled directions. Interpolate candidate points
    across the chords.
    If eligible points belong to the region, choose the largest nearest-training distance among
    them.
    If none belong, choose the point with the smallest predicted-response distance to the region.
    This fallback can return a one-sided boundary point, which is outside the strict region.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    A chord is the segment joining predicted-region endpoints along a sampled line.
    Project selected training starts into the proposal box without changing observations.
    Maximin chooses the candidate farthest from its nearest training design. The first
    output index is zero.
    A mapping stores option names and their values.
    """

    generator = np.random.default_rng() if rng is None else rng
    training, starts, directions, lower, upper = _line_inputs(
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
        resource_policy=resource_policy,
    )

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

    positive, _ = region_limit_line_search(
        criterion,
        starts,
        directions,
        design_space,
        max_iterations=max_line_search_iterations,
    )
    negative, _ = region_limit_line_search(
        criterion,
        starts,
        -directions,
        design_space,
        max_iterations=max_line_search_iterations,
    )
    first = starts + positive[:, None] * directions
    second = starts + negative[:, None] * -directions
    fraction = generator.random(size=(starts.shape[0], 1))
    candidates = first + fraction * (second - first)
    candidates = candidates[
        _candidate_eligibility(
            candidates, design_space, evaluation_ledger, allow_repeated_evaluations
        )
    ]
    if not candidates.shape[0]:
        return candidates.copy()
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
        return valid_candidates[selected : selected + 1].copy()
    selected = int(np.argmax(margin))
    return candidates[selected : selected + 1].copy()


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

    Notes
    -----
    Request latent uncertainty only when the predictor explicitly supports that quantity.
    Latent uncertainty describes the underlying response without observation noise.
    Generic predictors retain their ordinary prediction contract.
    Keep the quantity name so acquisition functions can validate the uncertainty they use.
    """
    prediction = _acquisition_prediction(model, designs)
    deviation = prediction.standard_deviation
    if prediction.mean.shape[0] != designs.shape[0] or measure_index >= prediction.mean.shape[1]:
        raise ValueError("model prediction does not contain an aligned requested measure")
    return Prediction(
        prediction.mean[:, measure_index : measure_index + 1],
        None if deviation is None else deviation[:, measure_index : measure_index + 1],
        prediction.uncertainty_kind,
    )


def sample_limit_optimal_acquisition(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    batch_trial_size: int = 10,
    acquisition_function: LimitAcquisition = gaussian_misclassification_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
    acquisition_parameters : float or mapping
        Nonnegative exploration factor or mapping containing ``ExplorationFactor``.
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
        Keyword settings forwarded to ``optimizer``.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept finite in-box candidates after reported nonconvergence, or raise RuntimeError.
        Coordinate/objective-only callbacks provide no convergence evidence and remain accepted.
        Configuration and callback errors propagate under either policy.
    rng : numpy.random.Generator, optional
        Generator controlling trial starts and stochastic optimizers.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Optimized candidate with the smallest optimizer objective.

    Notes
    -----
    Optimize the limit-acquisition callback from each supplied start.
    Choose the candidate with the lowest negative acquisition objective.
    Apply the configured policy to reported nonconvergence. A useful bounded candidate
    can exist before convergence; accepting it does not certify acquisition optimality.
    Standalone calls permit repeats; workflow callers can exclude ledger coordinates.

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
    count = _positive_integer(batch_trial_size, "batch_trial_size")
    generator = np.random.default_rng() if rng is None else rng
    starts = _sample(
        sampling_function, design_space, count, generator, sampling_options, resource_policy
    )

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
                **dict(acquisition_options or {}),
            ),
            "acquisition_function",
        ).reshape(-1)

    optimized = np.empty_like(starts)
    objective = np.empty(count, dtype=float)
    for index, start in enumerate(starts):
        optimizer_result = optimizer(
            acquisition,
            design_space,
            start,
            None,
            generator,
            **dict(optimizer_options or {}),
        )
        if isinstance(optimizer_result, AcquisitionOptimizationResult):
            accepted = accepted_optimizer_designs(
                optimizer_result, design_space, nonconvergence=nonconvergence
            )
            if accepted.shape != (1, design_space.dimension) or optimizer_result.objective is None:
                raise ValueError("optimizer result must contain one candidate and objective")
            candidate, candidate_objective = accepted[0], optimizer_result.objective[0]
        else:
            candidate, candidate_objective = optimizer_result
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
    if not allow_repeated_evaluations:
        # Replace known refinements with their novel starts, preserving the trial cap.
        known_refinements = ~_candidate_eligibility(
            optimized, design_space, evaluation_ledger, allow_repeated_evaluations
        )
        novel_starts = _candidate_eligibility(
            starts, design_space, evaluation_ledger, allow_repeated_evaluations
        )
        fallback = known_refinements & novel_starts
        if np.any(fallback):
            optimized[fallback] = starts[fallback]
            objective[fallback] = -acquisition(starts[fallback])
    eligible = _candidate_eligibility(
        optimized, design_space, evaluation_ledger, allow_repeated_evaluations
    )
    optimized, objective = optimized[eligible], objective[eligible]
    if not optimized.shape[0]:
        return optimized.copy()
    selected = int(np.argmin(objective))
    return optimized[selected : selected + 1].copy()


def sample_exploration_optimal_acquisition(
    model: RetainedPredictionModel,
    design_space: Box,
    measure_index: int,
    lower_limit: object,
    upper_limit: object,
    acquisition_parameters: object = None,
    *,
    sampling_function: BoxSamplingFunction = uniform_design_box_sampler,
    sampling_options: Mapping[str, object] | None = None,
    batch_trial_size: int = 10,
    acquisition_function: LimitAcquisition = gaussian_misclassification_acquisition,
    acquisition_options: Mapping[str, object] | None = None,
    optimizer: InternalAcquisitionOptimizer = scipy_internal_acquisition_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
    rng: np.random.Generator | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    evaluation_ledger: FloatArray | None = None,
    allow_repeated_evaluations: bool = True,
) -> FloatArray:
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
        Scalar or per-measure region limits.
        If both are supplied, target the interval, including both boundaries.
        If only upper is supplied, target predictions at or above it.
        If only lower is supplied, target predictions at or below it.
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
        Keyword settings forwarded to ``optimizer``.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        Accept finite in-box candidates after reported nonconvergence, or raise RuntimeError.
        Coordinate/objective-only callbacks provide no convergence evidence and remain accepted.
        Configuration and callback errors propagate under either policy.
    rng : numpy.random.Generator, optional
        Generator controlling starts and stochastic optimization.

    resource_policy : ResourceBudgetPolicy, optional
        Bounds sample rows and estimated known array storage before allocation.
        Defaults permit 2,000,000 rows and 512 mebibytes (MiB) of estimated arrays.
        Exceeding a bound raises OverflowError. The estimate excludes collaborator
        and pairwise-distance implementation workspace.
    evaluation_ledger : ndarray or None
        Previously evaluated coordinates supplied by a learning workflow.
    allow_repeated_evaluations : bool, default=True
        Preserve standalone repeated-design selection when True. False excludes
        ledger coordinates before ranking and returns an empty pool if none remain.

    Returns
    -------
    ndarray of shape (0 or 1, n_dimensions)
        Best nonviolating optimized candidate; if all violate, the optimizer's
        lowest-objective candidate is retained.

    Notes
    -----
    Optimize acquisition with the requested predicted-region constraint.
    If any eligible optimized candidate satisfies that constraint, rank only the satisfying
    candidates by gain.
    If all violate it, retain the eligible candidate with the lowest optimizer objective.
    This fallback can return a prediction outside the requested region.
    Retain optimizer status separately from candidate usefulness. A useful bounded candidate can
    exist before convergence.
    Accepting it does not certify acquisition optimality or predicted-region membership.

    These one-sided requests explore rejected response regions outside an acceptable interval.
    Learning these regions helps the surrogate distinguish acceptable and rejected designs.
    Membership uses predictions; new evaluations can disagree with them.

    Acquisition assigns a score for the next evaluation. A constraint residual at or
    below zero indicates predicted-region membership. This convention includes boundary points in
    every regional case.
    For one-sided requests, negate the interval deficit to constrain optimization to the
    corresponding exterior.
    The first output index is zero. A mapping stores option names and their values.
    A stochastic optimizer uses random choices; its result depends on the supplied
    random generator state.
    """

    del acquisition_parameters
    _training(model, design_space, measure_index)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    count = _positive_integer(batch_trial_size, "batch_trial_size")
    generator = np.random.default_rng() if rng is None else rng
    starts = _sample(
        sampling_function, design_space, count, generator, sampling_options, resource_policy
    )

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
                _single_measure_prediction(model, designs, measure_index),
                np.array([-np.inf]),
                np.array([np.inf]),
                np.inf,
                **dict(acquisition_options or {}),
            ),
            "acquisition_function",
        ).reshape(-1)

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
        predicted = _predict_measure(model, designs, measure_index)
        effective_lower = -np.inf if lower is None else lower
        effective_upper = np.inf if upper is None else upper
        deficit = measure_to_deficit(predicted[:, None], effective_lower, effective_upper)[0][:, 0]
        if lower is None or upper is None:
            deficit = -deficit
        return deficit

    optimized = np.empty_like(starts)
    objective = np.empty(count, dtype=float)
    for index, start in enumerate(starts):
        optimizer_result = optimizer(
            acquisition,
            design_space,
            start,
            constraint,
            generator,
            **dict(optimizer_options or {}),
        )
        if isinstance(optimizer_result, AcquisitionOptimizationResult):
            accepted = accepted_optimizer_designs(
                optimizer_result, design_space, nonconvergence=nonconvergence
            )
            if accepted.shape != (1, design_space.dimension) or optimizer_result.objective is None:
                raise ValueError("optimizer result must contain one candidate and objective")
            candidate, candidate_objective = accepted[0], optimizer_result.objective[0]
        else:
            candidate, candidate_objective = optimizer_result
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
    if not allow_repeated_evaluations:
        # Replace known refinements with their novel starts, preserving the trial cap.
        known_refinements = ~_candidate_eligibility(
            optimized, design_space, evaluation_ledger, allow_repeated_evaluations
        )
        novel_starts = _candidate_eligibility(
            starts, design_space, evaluation_ledger, allow_repeated_evaluations
        )
        fallback = known_refinements & novel_starts
        if np.any(fallback):
            optimized[fallback] = starts[fallback]
            objective[fallback] = -acquisition(starts[fallback])
    eligible = _candidate_eligibility(
        optimized, design_space, evaluation_ledger, allow_repeated_evaluations
    )
    optimized, objective = optimized[eligible], objective[eligible]
    if not optimized.shape[0]:
        return optimized.copy()
    violating = constraint(optimized) > 0
    if not np.all(violating):
        objective[violating] = np.inf
    selected = int(np.argmin(objective))
    return optimized[selected : selected + 1].copy()
