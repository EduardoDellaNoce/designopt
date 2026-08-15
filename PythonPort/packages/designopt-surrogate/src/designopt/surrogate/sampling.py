"""Active-learning candidate sampling workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np
from designopt.core import measure_normalization_factor, measure_to_deficit
from designopt.core.geometry import Box, region_limit_line_search, select_max_distance
from designopt.surrogate.active_learning import (
    BoxSamplingFunction,
    gaussian_misclassification_acquisition,
    uniform_design_box_sampler,
)
from designopt.surrogate.models import Prediction, SurrogateModel
from numpy.typing import NDArray
from scipy.optimize import minimize

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type ScalarAcquisition = Callable[[FloatArray], FloatArray]
type ConstraintFunction = Callable[[FloatArray], FloatArray]


class LimitAcquisition(Protocol):
    """Evaluate a limit acquisition with native keyword options."""

    def __call__(
        self,
        prediction: Prediction,
        lower_limits: FloatArray,
        upper_limits: FloatArray,
        exploration_factor: float,
        **options: object,
    ) -> FloatArray: ...


class InitialPointSelector(Protocol):
    """Select training-row indices, with replacement when desired."""

    def __call__(
        self,
        number_available: int,
        number_selected: int,
        rng: np.random.Generator,
        **options: object,
    ) -> IntArray: ...


class DirectionSamplingFunction(Protocol):
    """Generate line-search directions."""

    def __call__(
        self,
        number_directions: int,
        dimension: int,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray: ...


class InternalAcquisitionOptimizer(Protocol):
    """Optimize one acquisition start with an optional <=0 constraint."""

    def __call__(
        self,
        acquisition: ScalarAcquisition,
        design_space: Box,
        initial_design: FloatArray,
        constraint: ConstraintFunction | None,
        rng: np.random.Generator,
        **options: object,
    ) -> tuple[FloatArray, float]: ...


def random_initial_point_selector(
    number_available: int,
    number_selected: int,
    rng: np.random.Generator,
    **options: object,
) -> IntArray:
    """Select indices uniformly with replacement."""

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
    """Draw directions component-wise from [-1, 1]."""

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
) -> tuple[FloatArray, float]:
    """Use bounded SLSQP as the native constrained optimizer."""

    del rng

    def objective(point: FloatArray) -> float:
        return -float(np.asarray(acquisition(point[None, :]), dtype=float).reshape(-1)[0])

    constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:
        constraints = (
            {
                "type": "ineq",
                "fun": lambda point: -np.asarray(
                    constraint(np.asarray(point, dtype=float)[None, :]), dtype=float
                ).reshape(-1),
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
    return np.asarray(result.x, dtype=float), float(result.fun)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _candidate_count(parameters: object) -> int:
    value = parameters
    if isinstance(parameters, Mapping):
        for name in ("NumberOfCandidates", "number_of_candidates"):
            if name in parameters:
                value = parameters[name]
                break
        else:
            raise ValueError("acquisition_parameters must contain NumberOfCandidates")
    return _positive_integer(value, "NumberOfCandidates")


def _exploration_factor(parameters: object) -> float:
    value = parameters
    if isinstance(parameters, Mapping):
        for name in ("ExplorationFactor", "exploration_factor"):
            if name in parameters:
                value = parameters[name]
                break
        else:
            raise ValueError("acquisition_parameters must contain ExplorationFactor")
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError("ExplorationFactor must be a nonnegative scalar or infinity")
    factor = float(value)
    if factor < 0 or np.isnan(factor):
        raise ValueError("ExplorationFactor must be a nonnegative scalar or infinity")
    return factor


def _limit(value: object, measure_index: int, default: float) -> float:
    if value is None:
        return default
    array = np.asarray(value, dtype=float).reshape(-1)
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
    model: SurrogateModel,
    design_space: Box,
    measure_index: int,
) -> tuple[FloatArray, FloatArray]:
    if isinstance(measure_index, bool) or not isinstance(measure_index, int) or measure_index < 0:
        raise ValueError("measure_index must be a nonnegative integer")
    designs = model.design_samples
    measures = model.measures
    if designs is None or measures is None:
        raise ValueError("model must contain fitted training data")
    x = np.asarray(designs, dtype=float)
    y = np.asarray(measures, dtype=float)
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
) -> FloatArray:
    candidates = np.asarray(sampler(box, count, rng, **dict(options or {})), dtype=float)
    if (
        candidates.shape != (count, box.dimension)
        or np.any(~np.isfinite(candidates))
        or not np.all(box.classify(candidates)[0])
    ):
        raise ValueError("sampling_function returned invalid or out-of-bounds candidates")
    return candidates


def _predict_measure(model: SurrogateModel, designs: FloatArray, index: int) -> FloatArray:
    prediction = model.predict(designs).mean
    if index >= prediction.shape[1]:
        raise ValueError("model prediction does not contain the requested measure")
    return prediction[:, index]


def _grown_training_box(points: FloatArray, design_space: Box, growth_rate: float) -> Box:
    if not np.isfinite(growth_rate) or growth_rate < 0:
        raise ValueError("region_growth_rate must be nonnegative and finite")
    return Box(np.min(points, axis=0), np.max(points, axis=0)).grown(
        design_space, growth_rate
    )


def _region_membership_and_margin(
    measure: FloatArray,
    lower_limit: float | None,
    upper_limit: float | None,
) -> tuple[NDArray[np.bool_], FloatArray]:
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
    factor = float(measure_normalization_factor(measure[:, None], lower, upper)[0])
    return np.minimum(np.abs(lower - measure) / factor, np.abs(measure - upper) / factor)


def _cutoff(margin: FloatArray, minimum: float, maximum: float) -> NDArray[np.bool_]:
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


def sample_limit_random(
    model: SurrogateModel,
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
) -> FloatArray:
    """Sample a maximin design near either requested measure limit."""

    count = _candidate_count(acquisition_parameters)
    lower = _limit(lower_limit, measure_index, -np.inf)
    upper = _limit(upper_limit, measure_index, np.inf)
    if lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    training, training_measure = _training(model, design_space, measure_index)
    good = (training_measure >= lower) & (training_measure <= upper)
    region_points = training[good] if np.any(good) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng() if rng is None else rng
    candidates = _sample(sampling_function, region, count, generator, sampling_options)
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
    model: SurrogateModel,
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
) -> FloatArray:
    """Sample a maximin design in the requested predicted-measure region."""

    count = _candidate_count(acquisition_parameters)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    training, training_measure = _training(model, design_space, measure_index)
    in_region, _ = _region_membership_and_margin(training_measure, lower, upper)
    region_points = training[in_region] if np.any(in_region) else training
    region = _grown_training_box(region_points, design_space, region_growth_rate)
    generator = np.random.default_rng() if rng is None else rng
    candidates = _sample(sampling_function, region, count, generator, sampling_options)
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
    model: SurrogateModel,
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
) -> tuple[FloatArray, FloatArray, FloatArray, float | None, float | None]:
    count = _candidate_count(acquisition_parameters)
    if np.isnan(vector_norm) or vector_norm < 1:
        raise ValueError("vector_norm must be at least one or positive infinity")
    lower = None if exploration and lower_limit is None else _limit(
        lower_limit, measure_index, -np.inf
    )
    upper = None if exploration and upper_limit is None else _limit(
        upper_limit, measure_index, np.inf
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
    starts = starts_available[selected_indices]
    directions = np.asarray(
        direction_sampler(
            count,
            design_space.dimension,
            rng,
            **dict(direction_options or {}),
        ),
        dtype=float,
    )
    if directions.shape != starts.shape or np.any(~np.isfinite(directions)):
        raise ValueError("direction_sampling_function returned an invalid matrix")
    norms = np.linalg.norm(directions, ord=vector_norm, axis=1)
    if np.any(norms == 0):
        raise ValueError("direction_sampling_function returned a zero direction")
    return training, starts, directions / norms[:, None], lower, upper


def sample_limit_line_search(
    model: SurrogateModel,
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
) -> FloatArray:
    """Search both ray directions for predicted limit-boundary points."""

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
    )
    assert lower is not None and upper is not None

    def criterion(designs: FloatArray) -> NDArray[np.bool_]:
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
    model: SurrogateModel,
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
) -> FloatArray:
    """Interpolate across predicted regional chords and select maximin."""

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
    )

    def criterion(designs: FloatArray) -> NDArray[np.bool_]:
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
    valid, margin = _region_membership_and_margin(
        _predict_measure(model, candidates, measure_index), lower, upper
    )
    if np.any(valid):
        valid_candidates = candidates[valid]
        selected = int(select_max_distance(
            training,
            valid_candidates,
            1,
            metric=distance_metric,
            distance_options=distance_options,
        )[0])
        return valid_candidates[selected : selected + 1].copy()
    selected = int(np.argmax(margin))
    return candidates[selected : selected + 1].copy()


def _single_measure_prediction(
    model: SurrogateModel,
    designs: FloatArray,
    measure_index: int,
) -> Prediction:
    prediction = model.predict(designs)
    deviation = prediction.standard_deviation
    return Prediction(
        prediction.mean[:, measure_index : measure_index + 1],
        None if deviation is None else deviation[:, measure_index : measure_index + 1],
    )


def sample_limit_optimal_acquisition(
    model: SurrogateModel,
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
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Optimize Gaussian limit acquisition from a batch of trial starts."""

    _training(model, design_space, measure_index)
    factor = _exploration_factor(acquisition_parameters)
    lower = _limit(lower_limit, measure_index, -np.inf)
    upper = _limit(upper_limit, measure_index, np.inf)
    if lower > upper:
        raise ValueError("lower_limit must not exceed upper_limit")
    count = _positive_integer(batch_trial_size, "batch_trial_size")
    generator = np.random.default_rng() if rng is None else rng
    starts = _sample(sampling_function, design_space, count, generator, sampling_options)

    def acquisition(designs: FloatArray) -> FloatArray:
        return np.asarray(
            acquisition_function(
                _single_measure_prediction(model, designs, measure_index),
                np.array([lower]),
                np.array([upper]),
                factor,
                **dict(acquisition_options or {}),
            ),
            dtype=float,
        ).reshape(-1)

    optimized = np.empty_like(starts)
    objective = np.empty(count, dtype=float)
    for index, start in enumerate(starts):
        optimized[index], objective[index] = optimizer(
            acquisition,
            design_space,
            start,
            None,
            generator,
            **dict(optimizer_options or {}),
        )
    selected = int(np.argmin(objective))
    return optimized[selected : selected + 1].copy()


def sample_exploration_optimal_acquisition(
    model: SurrogateModel,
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
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Optimize pure uncertainty subject to the requested prediction region."""

    del acquisition_parameters
    _training(model, design_space, measure_index)
    lower = None if lower_limit is None else _limit(lower_limit, measure_index, -np.inf)
    upper = None if upper_limit is None else _limit(upper_limit, measure_index, np.inf)
    count = _positive_integer(batch_trial_size, "batch_trial_size")
    generator = np.random.default_rng() if rng is None else rng
    starts = _sample(sampling_function, design_space, count, generator, sampling_options)

    def acquisition(designs: FloatArray) -> FloatArray:
        return np.asarray(
            acquisition_function(
                _single_measure_prediction(model, designs, measure_index),
                np.array([-np.inf]),
                np.array([np.inf]),
                np.inf,
                **dict(acquisition_options or {}),
            ),
            dtype=float,
        ).reshape(-1)

    def constraint(designs: FloatArray) -> FloatArray:
        predicted = _predict_measure(model, designs, measure_index)
        effective_lower = -np.inf if lower is None else lower
        effective_upper = np.inf if upper is None else upper
        deficit = measure_to_deficit(
            predicted[:, None], effective_lower, effective_upper
        )[0][:, 0]
        if lower is None or upper is None:
            deficit = -deficit
        return deficit

    optimized = np.empty_like(starts)
    objective = np.empty(count, dtype=float)
    for index, start in enumerate(starts):
        optimized[index], objective[index] = optimizer(
            acquisition,
            design_space,
            start,
            constraint,
            generator,
            **dict(optimizer_options or {}),
        )
    violating = constraint(optimized) > 0
    if not np.all(violating):
        objective[violating] = np.inf
    selected = int(np.argmin(objective))
    return optimized[selected : selected + 1].copy()
