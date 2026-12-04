# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tests for random, line-search, and optimized candidate sampling for limits and exploration.

A coordinate model predicts y = x, so limit boundaries and outside regions give analytic
selections.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    AcquisitionOptimizationResult,
    CandidateSelection,
    GaussianProcessSurrogate,
    LinearSurrogate,
    Prediction,
    default_candidate_count,
    sample_exploration_line_search,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_line_search,
    sample_limit_optimal_acquisition,
    sample_limit_random,
)
from designoptpy.surrogate.sampling import _novel

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateModel:
    """Retain observations and predict y = x in every output with unit deviation."""

    def __init__(self) -> None:
        """Start without retained observations."""
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> CoordinateModel:
        """Retain the observations without numerical fitting."""
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first coordinate in each output column with unit deviation."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean))


def coordinate_model(*designs: float) -> CoordinateModel:
    """Fit the coordinate model to one-dimensional designs equal to their responses."""
    samples = np.array(designs, dtype=float)[:, None]
    return CoordinateModel().fit(samples, samples)


def first_point(available: int, count: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Select the first retained observation as every line-search start."""
    del available, rng
    return np.zeros(count, dtype=np.int64)


def positive_direction(count: int, dimension: int, rng: np.random.Generator) -> FloatArray:
    """Return the all-ones search direction on every row."""
    del rng
    return np.ones((count, dimension))


def test_random_limit_and_exploration_routes_cover_regions_and_options() -> None:
    """Random routes honor counts, vector limits, both outside regions, and cutoff validation."""
    model = coordinate_model(0.0, 0.5, 1.0)
    candidates = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])
    requested_counts: list[int] = []

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Record the requested pool size and return the controlled candidates."""
        requested_counts.append(count)
        return candidates.copy()

    limit = sample_limit_random(
        model,
        UNIT_BOX,
        0,
        np.array([0.25, -10.0]),
        np.array([0.75, 10.0]),
        {"NumberOfCandidates": 5},
        sampling_function=sampler,
        region_growth_rate=1.0,
        rng=np.random.default_rng(4),
    ).designs
    assert float(np.min(np.abs(limit - np.array([0.25, 0.75])))) < 1e-12
    above = sample_exploration_random(
        model,
        UNIT_BOX,
        0,
        None,
        0.75,
        {"number_of_candidates": 5},
        sampling_function=sampler,
        region_growth_rate=1.0,
    ).designs
    assert float(above[0, 0]) == pytest.approx(0.9, abs=1e-12)
    below = sample_exploration_random(
        model, UNIT_BOX, 0, 0.25, None, 5, sampling_function=sampler, region_growth_rate=1.0
    ).designs
    assert float(below[0, 0]) == pytest.approx(0.1, abs=1e-12)
    assert requested_counts and set(requested_counts) == {5}
    with pytest.raises(ValueError, match="minimum_tolerance"):
        sample_limit_random(
            model,
            UNIT_BOX,
            0,
            0.25,
            0.75,
            5,
            minimum_tolerance_cutoff=0.1,
            maximum_tolerance_cutoff=0.01,
        )


def test_random_exploration_selects_the_farthest_eligible_candidate() -> None:
    """Random exploration selects the eligible candidate farthest from all observations."""
    selected = sample_exploration_random(
        coordinate_model(0.0, 0.5, 1.0),
        UNIT_BOX,
        0,
        0.2,
        0.45,
        2,
        # Both candidates lie in [0.2, 0.45]. Their nearest-observation distances are 0.25 and 0.1.
        sampling_function=lambda box, count, rng: np.array([[0.25], [0.4]]),
        region_growth_rate=1.0,
    ).designs
    assert_allclose(selected, [[0.25]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("function", [sample_limit_random, sample_exploration_random])
def test_random_routes_retain_the_candidate_closest_to_unreached_limits(
    function: Callable[..., CandidateSelection],
) -> None:
    """Without a regional candidate, random routes retain the candidate closest to the limits."""
    selected = function(
        coordinate_model(0.0, 0.5, 1.0),
        UNIT_BOX,
        0,
        0.6,
        0.8,
        2,
        # Both responses lie outside [0.6, 0.8], at boundary distances 0.2 and 0.15. Neither meets
        # the default maximum cutoff 0.1, so 0.95 is the closest fallback without region membership.
        sampling_function=lambda box, count, rng: np.array([[0.4], [0.95]]),
        region_growth_rate=1.0,
    ).designs
    assert_allclose(selected, [[0.95]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("function", [sample_limit_random, sample_exploration_random])
def test_random_sampling_is_reproducible_for_integer_and_mapping_counts(
    function: Callable[..., CandidateSelection],
) -> None:
    """Equal seeds give equal random samples for integer and mapping candidate counts."""
    model = coordinate_model(0.0, 0.5, 1.0)
    first, second = (
        function(
            model,
            UNIT_BOX,
            0,
            0.25,
            0.75,
            count,
            region_growth_rate=1.0,
            rng=np.random.default_rng(41),
        ).designs
        for count in (20, {"NumberOfCandidates": 20})
    )
    assert_allclose(first, second, atol=1e-12)


def test_narrowed_domain_samplers_preserve_historical_observations() -> None:
    """Random and ray routes propose inside a narrowed box and keep exterior observations."""
    model = coordinate_model(0.0, 1.0)
    box = Box([0.25], [0.75])
    random_options = {"rng": np.random.default_rng(41)}
    line_options = {
        "initial_point_selector": first_point,
        "direction_sampling_function": positive_direction,
        "max_line_search_iterations": 15,
        "rng": np.random.default_rng(42),
    }
    # The limit requests select the exterior lower observation 0.0 as a seed, and the exploration
    # requests select the exterior upper observation 1.0.
    limit_random = sample_limit_random(model, box, 0, -np.inf, 0.5, 2, **random_options)
    explore_random = sample_exploration_random(model, box, 0, None, 0.5, 2, **random_options)
    limit_line = sample_limit_line_search(model, box, 0, -np.inf, 0.5, 2, **line_options)
    explore_line = sample_exploration_line_search(model, box, 0, None, 0.5, 2, **line_options)
    proposals = np.vstack(
        [
            selection.designs
            for selection in (limit_random, explore_random, limit_line, explore_line)
        ]
    )
    assert np.all(box.classify(proposals)[0])
    assert np.all(np.vstack((limit_random.designs, limit_line.designs)) <= 0.5)
    assert np.all(np.vstack((explore_random.designs, explore_line.designs)) > 0.5)
    assert_allclose(limit_line.designs, [[0.5]], atol=1e-4)
    assert_allclose(model.design_samples, [[0.0], [1.0]], atol=1e-12)
    assert_allclose(model.measures, [[0.0], [1.0]], atol=1e-12)


def test_line_search_limit_route_finds_a_limit_boundary() -> None:
    """A positive ray from x = 0 reaches the response limit 0.25 or 0.75."""
    boundary = sample_limit_line_search(
        coordinate_model(0.0, 0.5, 1.0),
        UNIT_BOX,
        0,
        0.25,
        0.75,
        {"NumberOfCandidates": 1},
        initial_point_selector=first_point,
        direction_sampling_function=positive_direction,
        max_line_search_iterations=15,
        rng=np.random.default_rng(7),
    ).designs
    assert float(np.min(np.abs(boundary - np.array([0.25, 0.75])))) < 1e-3


def test_line_search_limit_route_keeps_box_face_points_inside_the_box() -> None:
    """A line-search ray that ends at a box face returns a design inside the box."""
    box = Box(np.full(2, -6.0), np.full(2, 6.0))
    samples = np.array([[0.1, 0.1]])
    model = CoordinateModel().fit(samples, samples[:, :1])

    def fixed_direction(count: int, dimension: int, rng: np.random.Generator) -> FloatArray:
        """Return the direction (-20, -21) on every row."""
        del dimension, rng
        return np.tile([-20.0, -21.0], (count, 1))

    # The limits hold every prediction, so the ray ends at the box-boundary step. For this start
    # and direction, start + step * direction rounds one unit in the last place past a face.
    designs = sample_limit_line_search(
        model,
        box,
        0,
        -100.0,
        100.0,
        {"NumberOfCandidates": 1},
        initial_point_selector=first_point,
        direction_sampling_function=fixed_direction,
    ).designs
    assert designs.shape == (1, 2)
    assert np.all(box.classify(designs)[0])


def test_exploration_line_search_interpolates_a_chord_whose_width_overflows() -> None:
    """A chord wider than the float64 range gives its interpolated point, not a box face."""
    box = Box(np.array([-1e308]), np.array([1e308]))
    fraction = np.random.default_rng(0).random()
    designs = sample_exploration_line_search(
        coordinate_model(0.0),
        box,
        0,
        -np.inf,
        np.inf,
        1,
        initial_point_selector=first_point,
        direction_sampling_function=positive_direction,
        rng=0,
    ).designs
    # Every prediction lies in the interval, so the chord spans the box and its width 2e308
    # overflows. The chord point (1 - t) * 1e308 + t * (-1e308) uses the first draw t of seed 0.
    assert_allclose(designs, [[(1.0 - fraction) * 1e308 - fraction * 1e308]], rtol=1e-12)


@pytest.mark.parametrize(
    "lower,upper,inside",
    [
        (0.25, 0.75, lambda value: 0.25 <= value <= 0.75),
        (None, 0.75, lambda value: value > 0.75),
        (0.25, None, lambda value: value < 0.25),
    ],
)
def test_line_search_exploration_reaches_each_requested_region(
    lower: float | None, upper: float | None, inside: Callable[[float], bool]
) -> None:
    """Ray exploration reaches the interval and both exterior regions for both count forms."""
    model = coordinate_model(0.0, 0.5, 1.0)
    first, second = (
        sample_exploration_line_search(
            model,
            UNIT_BOX,
            0,
            lower,
            upper,
            count,
            initial_point_selector=first_point,
            direction_sampling_function=positive_direction,
            max_line_search_iterations=15,
            rng=np.random.default_rng(13),
        ).designs
        for count in (1, {"NumberOfCandidates": 1})
    )
    assert_allclose(first, second, atol=1e-12)
    assert inside(float(first[0, 0]))


def test_optimal_routes_forward_callbacks_and_filter_exploration_region() -> None:
    """Optimal routes forward callback options and prefer regional candidates over a fallback."""
    model = coordinate_model(0.0, 0.5, 1.0)
    received: list[tuple[float, FloatArray, FloatArray]] = []

    def acquisition(
        prediction: Prediction, lower: FloatArray, upper: FloatArray, factor: float
    ) -> FloatArray:
        """Record the factor and limits, then score each design by its predicted mean."""
        received.append((factor, lower, upper))
        return prediction.mean[:, 0]

    def optimizer(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Keep the start; return its negative acquisition, or -x if constrained."""
        del box, rng
        if constraint is None:
            return start.copy(), -float(objective(start[None, :])[0])
        return start.copy(), -float(start[0])

    selected = sample_limit_optimal_acquisition(
        model,
        UNIT_BOX,
        0,
        0.0,
        1.0,
        {"ExplorationFactor": 3.0},
        sampling_function=lambda box, count, rng: np.array([[0.2], [0.8]]),
        batch_trial_size=2,
        acquisition_function=acquisition,
        optimizer=optimizer,
    ).designs
    assert_allclose(selected, [[0.8]], rtol=1e-12, atol=1e-12)
    assert received
    for factor, lower, upper in received:
        assert factor == pytest.approx(3.0, abs=1e-12)
        assert_allclose(lower, [0.0], rtol=1e-12, atol=1e-12)
        assert_allclose(upper, [1.0], rtol=1e-12, atol=1e-12)

    def explore(starts: FloatArray) -> CandidateSelection:
        """Select one candidate for the predicted interval [0.4, 0.6] from the given starts."""
        return sample_exploration_optimal_acquisition(
            model,
            UNIT_BOX,
            0,
            0.4,
            0.6,
            sampling_function=lambda box, count, rng: starts.copy(),
            batch_trial_size=2,
            acquisition_function=lambda prediction, lower, upper, factor: prediction.mean[:, 0],
            optimizer=optimizer,
        )

    member = explore(np.array([[0.5], [0.9]]))
    assert_allclose(member.designs, [[0.5]], rtol=1e-12, atol=1e-12)
    assert member.used_region_fallback is False
    # Both starts violate [0.4, 0.6]; the best bounded candidate remains useful, and the
    # selection reports the fallback. The optimizer objective -x gives acquisition 0.9.
    fallback = explore(np.array([[0.8], [0.9]]))
    assert_allclose(fallback.designs, [[0.9]], rtol=1e-12, atol=1e-12)
    assert fallback.used_region_fallback is True
    assert not np.any(fallback.is_in_requested_region)
    assert_allclose(fallback.acquisition, [0.9], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("lower", "upper", "boundary", "interior"),
    [(0.25, None, 0.25, 0.1), (None, 0.75, 0.75, 0.9)],
)
def test_optimal_exploration_puts_a_one_sided_limit_outside_the_region(
    lower: float | None, upper: float | None, boundary: float, interior: float
) -> None:
    """A prediction equal to a one-sided limit is a fallback, not an exterior-region member."""
    model = coordinate_model(0.0, 0.5, 1.0)

    def optimizer(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Keep the start; give the boundary design the objective -1 and others -0.5."""
        del objective, box, constraint, rng
        return start.copy(), -1.0 if float(start[0]) == boundary else -0.5

    def explore(starts: FloatArray) -> CandidateSelection:
        """Run controlled exploration for the one-sided exterior region."""
        return sample_exploration_optimal_acquisition(
            model,
            UNIT_BOX,
            0,
            lower,
            upper,
            sampling_function=lambda box, count, rng: starts.copy(),
            batch_trial_size=starts.shape[0],
            acquisition_function=lambda prediction, lower, upper, factor: prediction.mean[:, 0],
            optimizer=optimizer,
        )

    # A lower limit alone asks for predictions strictly below it, and an upper limit alone asks
    # for predictions strictly above it. The optimizer prefers the boundary design, so only the
    # strict region check can select the interior design.
    member = explore(np.array([[boundary], [interior]]))
    assert_allclose(member.designs, [[interior]], rtol=0.0, atol=1e-12)
    assert member.used_region_fallback is False
    assert np.all(member.is_in_requested_region)
    alone = explore(np.array([[boundary]]))
    assert_allclose(alone.designs, [[boundary]], rtol=0.0, atol=1e-12)
    assert alone.used_region_fallback is True
    assert not np.any(alone.is_in_requested_region)


def test_optimal_exploration_without_limits_raises_before_sampling() -> None:
    """Optimal exploration without any limit raises before any sampling work."""

    def sampler(box: Box, count: int, rng: np.random.Generator) -> Never:
        """Fail if a request without limits reaches sampling."""
        raise AssertionError("sampling ran before the missing-region check")

    with pytest.raises(ValueError, match="at least one limit"):
        sample_exploration_optimal_acquisition(
            coordinate_model(0.0, 1.0), UNIT_BOX, 0, None, None, sampling_function=sampler
        )


@pytest.mark.parametrize(
    ("count", "error"),
    [
        (0, ValueError),
        (-1, ValueError),
        (1.5, TypeError),
        (np.inf, TypeError),
        (np.nan, TypeError),
        ({"NumberOfCandidates": "three"}, TypeError),
    ],
)
def test_sampling_rejects_invalid_candidate_counts(
    count: int | float | dict[str, str], error: type[Exception]
) -> None:
    """Wrong-type candidate counts raise TypeError, and integers below one raise ValueError."""
    with pytest.raises(error, match="NumberOfCandidates"):
        sample_exploration_line_search(
            coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 0.25, 0.75, count
        )


@pytest.mark.parametrize(
    ("dimension", "count"), [(1, 1_000_000), (15, 1_000_000), (16, 958_698), (20, 789_516)]
)
def test_default_candidate_count_follows_the_dimension_rule(dimension: int, count: int) -> None:
    """The default pool has min(1_000_000, floor(53_687_091 / (3 * d + 8))) rows."""
    # For d = 16 and d = 20 the divisors are 56 and 68.
    assert default_candidate_count(dimension) == count


def test_default_candidate_count_rejects_a_dimension_below_one() -> None:
    """The default candidate count rejects a design space without variables."""
    with pytest.raises(ValueError, match="n_dimensions"):
        default_candidate_count(0)


@pytest.mark.parametrize(
    "function,token",
    [
        (sample_exploration_random, "NumberOfCandidates"),
        (sample_exploration_line_search, "NumberOfCandidates"),
        (sample_limit_optimal_acquisition, "ExplorationFactor"),
    ],
)
def test_sampling_rejects_mappings_without_their_required_field(
    function: Callable[..., CandidateSelection], token: str
) -> None:
    """An option mapping without the route's required field raises an error naming that field."""
    with pytest.raises(ValueError, match=token):
        function(coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 0.0, 1.0, {"WrongField": 1})


def test_sampling_rejects_reversed_limits_and_unfitted_models() -> None:
    """Reversed limits and an unfitted model raise before sampling."""
    with pytest.raises(ValueError, match="must not exceed"):
        sample_limit_random(coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 2.0, 1.0, 1)
    with pytest.raises(ValueError, match="fitted training data"):
        sample_limit_random(CoordinateModel(), UNIT_BOX, 0, 0.0, 1.0, 1)


def test_low_level_sampling_callbacks_receive_all_option_mappings() -> None:
    """Sampler, selector, direction, acquisition, and optimizer callbacks receive their options."""
    model = coordinate_model(0.0, 0.5, 1.0)
    calls: list[tuple[str, int]] = []

    def sampler(box: Box, count: int, rng: np.random.Generator, *, sample_token: int) -> FloatArray:
        """Record the token and return equally spaced rows across the box."""
        calls.append(("sample", sample_token))
        return np.linspace(box.lower[0], box.upper[0], count)[:, None]

    def selector(
        available: int, count: int, rng: np.random.Generator, *, selector_token: int
    ) -> NDArray[np.int64]:
        """Record the token and select the first observation for every start."""
        calls.append(("selector", selector_token))
        return np.zeros(count, dtype=np.int64)

    def directions(
        count: int, dimension: int, rng: np.random.Generator, *, direction_token: int
    ) -> FloatArray:
        """Record the token and return all-ones directions."""
        calls.append(("direction", direction_token))
        return np.ones((count, dimension))

    def acquisition(
        prediction: Prediction,
        lower: FloatArray,
        upper: FloatArray,
        factor: float,
        *,
        acquisition_token: int,
    ) -> FloatArray:
        """Record the token and score each row by its first predicted mean."""
        calls.append(("acquisition", acquisition_token))
        return prediction.mean[:, 0]

    def optimizer(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
        *,
        optimizer_token: int,
    ) -> tuple[FloatArray, float]:
        """Record the token and return the start with its negative acquisition."""
        calls.append(("optimizer", optimizer_token))
        return start.copy(), -float(objective(start[None, :])[0])

    sample_limit_random(
        model,
        UNIT_BOX,
        0,
        0.25,
        0.75,
        5,
        sampling_function=sampler,
        sampling_options={"sample_token": 11},
    )
    sample_limit_line_search(
        model,
        UNIT_BOX,
        0,
        0.25,
        0.75,
        1,
        initial_point_selector=selector,
        initial_point_selection_options={"selector_token": 13},
        direction_sampling_function=directions,
        direction_sampling_options={"direction_token": 17},
    )
    selected = sample_limit_optimal_acquisition(
        model,
        UNIT_BOX,
        0,
        0.25,
        0.75,
        {"ExplorationFactor": 2.0},
        sampling_function=sampler,
        sampling_options={"sample_token": 19},
        batch_trial_size=2,
        acquisition_function=acquisition,
        acquisition_options={"acquisition_token": 23},
        optimizer=optimizer,
        optimizer_options={"optimizer_token": 29},
    ).designs
    assert {
        ("sample", 11),
        ("selector", 13),
        ("direction", 17),
        ("sample", 19),
        ("acquisition", 23),
        ("optimizer", 29),
    } <= set(calls)
    assert selected.shape == (1, 1)
    assert np.all(UNIT_BOX.classify(selected)[0])


@pytest.mark.parametrize(
    "sampler", [sample_limit_optimal_acquisition, sample_exploration_optimal_acquisition]
)
@pytest.mark.parametrize("point,value", [(np.array([2.0]), 0.0), (np.array([0.5]), np.nan)])
def test_optimal_sampler_rejects_invalid_optimizer_output(
    sampler: Callable[..., CandidateSelection], point: np.ndarray, value: float
) -> None:
    """Optimal samplers reject optimizer designs outside the box and not-a-number objectives."""
    model = GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
        np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
    )
    with pytest.raises(ValueError, match="optimizer"):
        sampler(
            model,
            Box([0], [1]),
            0,
            0.0,
            1.0,
            1.0,
            batch_trial_size=1,
            optimizer=lambda *args, **kwargs: (point, value),
        )


def test_selected_output_acquisition_retains_named_latent_uncertainty() -> None:
    """Selecting one Gaussian process (GP) output passes its latent deviation to acquisition."""
    model = GaussianProcessSurrogate(
        basis="zero",
        kernel_candidates=None,
        basis_candidates=None,
        standardize=False,
        length_scale=1.0,
        signal_standard_deviation=1.0,
        noise_standard_deviation=0.5,
        uncertainty_kind="latent",
        optimize_hyperparameters=False,
    ).fit(np.array([[0.0]]), np.array([[0.0, 0.0]]))
    scores: list[float] = []

    def optimizer(
        acquisition: Callable[[np.ndarray], np.ndarray],
        box: Box,
        start: np.ndarray,
        constraint: Callable[[np.ndarray], np.ndarray] | None,
        rng: np.random.Generator,
        **options: object,
    ) -> tuple[np.ndarray, float]:
        """Record the acquisition at the start and return the start with the negated score."""
        score = float(acquisition(start[None, :])[0])
        scores.append(score)
        return start.copy(), -score

    selected = sample_limit_optimal_acquisition(
        model,
        Box([0.0], [1.0]),
        1,
        0.0,
        1.0,
        2.0,
        sampling_function=lambda box, count, rng: np.zeros((count, 1)),
        batch_trial_size=1,
        acquisition_options={"uncertainty_kind": "latent"},
        optimizer=optimizer,
    ).designs
    assert_allclose(selected, [[0.0]], atol=1e-12)
    # Unit signal variance and noise variance 0.25 give the latent variance 1 - 1 / 1.25 = 0.2 at
    # the observation. With factor 2 and limits [0, 1] at mean 0, the margin is 2 * sqrt(0.2).
    assert_allclose(scores, [0.8944271909999159], atol=1e-12)


@pytest.mark.parametrize("route", ["limit", "exploration"])
def test_standalone_gp_acquisition_uses_named_latent_uncertainty(route: str) -> None:
    """Standalone samplers pass latent GP deviations, not response deviations, to acquisition."""
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        noise_standard_deviation=0.5,
        optimize_hyperparameters=False,
        standardize=False,
    ).fit([[0.0], [1.0]], [0.0, 2.0])
    starts = np.array([[0.3], [0.7]])
    captured: list[Prediction] = []

    def acquisition(
        prediction: Prediction, lower: np.ndarray, upper: np.ndarray, factor: float
    ) -> np.ndarray:
        """Record the prediction and score each row by its deviation."""
        captured.append(prediction)
        return prediction.standard_deviation[:, 0]

    def optimize(
        acquisition: Callable[[np.ndarray], np.ndarray],
        box: Box,
        start: np.ndarray,
        constraint: Callable[[np.ndarray], np.ndarray] | None,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult:
        """Evaluate the start and return it as a converged one-row result."""
        score = acquisition(start[None, :])
        return AcquisitionOptimizationResult(start[None, :], -score, True, "converged", 1, 0)

    sampler = (
        sample_limit_optimal_acquisition
        if route == "limit"
        else sample_exploration_optimal_acquisition
    )
    result = sampler(
        model,
        Box([0.0], [1.0]),
        0,
        -np.inf,
        1.0,
        0.0,
        sampling_function=lambda box, count, rng: starts,
        batch_trial_size=2,
        acquisition_function=acquisition,
        optimizer=optimize,
        rng=np.random.default_rng(1),
    ).designs
    # The response variance exceeds the latent variance by the noise variance 0.25.
    assert np.all(Box([0.0], [1.0]).classify(result)[0])
    assert all(prediction.uncertainty_kind == "latent" for prediction in captured)
    deviations = np.vstack([prediction.standard_deviation for prediction in captured])
    assert_allclose(
        model.predict(starts).standard_deviation ** 2 - deviations**2, [[0.25], [0.25]], atol=1e-12
    )


def test_line_sampler_rejects_complex_direction_before_casting() -> None:
    """The line sampler rejects complex directions instead of dropping their imaginary parts."""
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    with pytest.raises(ValueError, match="direction_sampling_function"):
        sample_limit_line_search(
            model,
            Box([0.0], [1.0]),
            0,
            0.25,
            0.75,
            1,
            direction_sampling_function=lambda count, dimension, rng: np.full(
                (count, dimension), 1.0 + 1.0j
            ),
        )


def test_line_direction_scale_preserves_boundary_coordinates() -> None:
    """Extreme finite direction magnitudes give the same normalized rays as unit magnitudes."""
    model = LinearSurrogate().fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0], [1.0]]))

    def candidate(scale: float) -> np.ndarray:
        """Find a response boundary along a direction with the given positive magnitude."""
        return sample_limit_line_search(
            model,
            Box([0.0, 0.0], [1.0, 1.0]),
            0,
            0.25,
            0.75,
            1,
            vector_norm=1.0,
            initial_point_selector=first_point,
            direction_sampling_function=lambda count, dimension, rng: np.full(
                (count, dimension), scale
            ),
            rng=np.random.default_rng(3),
        ).designs

    assert_allclose(candidate(1e308), candidate(1.0), atol=1e-8)


@pytest.mark.parametrize("sampler", [sample_limit_random, sample_exploration_random])
def test_regional_random_sampling_filters_known_rows_before_region_ranking(
    sampler: Callable[..., CandidateSelection],
) -> None:
    """A known boundary candidate cannot hide a novel regional candidate in random sampling."""
    selected = sampler(
        coordinate_model(0.5),
        Box([0], [1]),
        0,
        0.0,
        0.5,
        2,
        region_growth_rate=1.0,
        sampling_function=lambda *_: np.array([[0.5], [0.25]]),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    ).designs
    assert_allclose(selected, [[0.25]], atol=1e-12)


@pytest.mark.parametrize(
    ("ledger", "allow_repeats", "expected_novel"),
    [
        (np.array([[0.5]]), False, 1),
        (np.array([[0.5]]), True, 3),
        (np.array([[0.5], [0.25]]), False, 0),
    ],
    ids=["known-and-repeated-rows", "repeats-allowed", "all-known"],
)
@pytest.mark.parametrize("sampler", [sample_limit_random, sample_exploration_random])
def test_random_samplers_report_pool_and_novel_counts(
    sampler: Callable[..., CandidateSelection],
    ledger: FloatArray,
    allow_repeats: bool,
    expected_novel: int,
) -> None:
    """Random samplers report the pool size and the rows left after repeat removal."""
    # With the ledger 0.5 and no repeats, the filter removes the known row and the second 0.25.
    selection = sampler(
        coordinate_model(0.5),
        Box([0], [1]),
        0,
        0.0,
        0.5,
        3,
        region_growth_rate=1.0,
        sampling_function=lambda *_: np.array([[0.5], [0.25], [0.25]]),
        evaluation_ledger=ledger,
        allow_repeated_evaluations=allow_repeats,
    )
    assert selection.proposed_candidates == 3
    assert selection.novel_candidates == expected_novel
    assert selection.designs.shape == ((0, 1) if expected_novel == 0 else (1, 1))


@pytest.mark.parametrize(
    "sampler", [sample_limit_optimal_acquisition, sample_exploration_optimal_acquisition]
)
def test_regional_optimized_known_rows_leave_novel_starts_available(
    sampler: Callable[..., CandidateSelection],
) -> None:
    """A refinement that collapses onto a known point leaves a novel start eligible."""

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return a known coordinate with a high optimizer gain."""
        return np.array([0.5]), -10.0

    selected = sampler(
        coordinate_model(0.5),
        Box([0], [1]),
        0,
        0.0,
        1.0,
        0.0,
        batch_trial_size=2,
        optimizer=optimizer,
        sampling_function=lambda *_: np.array([[0.25], [0.75]]),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    ).designs
    assert selected.shape == (1, 1)
    assert min(abs(selected[0, 0] - 0.25), abs(selected[0, 0] - 0.75)) <= 1e-12


type _TrialOutcome = AcquisitionOptimizationResult | tuple[FloatArray, float]


def _scripted_trials(
    sampler: Callable[..., CandidateSelection],
    outcomes: Mapping[float, _TrialOutcome],
    *,
    ledger: FloatArray | None,
    allow_repeats: bool,
) -> CandidateSelection:
    """Run a two-trial optimal sampler whose optimizer returns a fixed outcome per start.

    Parameters
    ----------
    outcomes : Mapping[float, _TrialOutcome]
        Optimizer output for the starts 0.25 and 0.75: a full record or a
        ``(design, objective)`` pair.
    """

    def optimizer(
        acquisition: object, design_space: Box, start: FloatArray, *_: object, **__: object
    ) -> _TrialOutcome:
        """Return the scripted outcome for the start coordinate."""
        del acquisition, design_space
        return outcomes[float(start[0])]

    return sampler(
        coordinate_model(0.5),
        Box([0], [1]),
        0,
        0.0,
        1.0,
        batch_trial_size=2,
        optimizer=optimizer,
        sampling_function=lambda *_: np.array([[0.25], [0.75]]),
        evaluation_ledger=ledger,
        allow_repeated_evaluations=allow_repeats,
    )


@pytest.mark.parametrize("coordinate_only", [False, True])
@pytest.mark.parametrize(
    "sampler", [sample_limit_optimal_acquisition, sample_exploration_optimal_acquisition]
)
def test_optimal_samplers_report_each_trial_and_its_start_replacement(
    sampler: Callable[..., CandidateSelection],
    coordinate_only: bool,
) -> None:
    """Each trial keeps its optimizer record, and the selection marks start replacements."""
    outcomes: dict[float, _TrialOutcome] = (
        {0.25: (np.array([0.5]), -1.0), 0.75: (np.array([0.9]), -2.0)}
        if coordinate_only
        else {
            0.25: AcquisitionOptimizationResult(
                np.array([[0.5]]), np.array([-1.0]), True, "converged", 4, 2
            ),
            0.75: AcquisitionOptimizationResult(
                np.array([[0.9]]), np.array([-2.0]), False, "iteration_limit", 6, 3
            ),
        }
    )
    # Start 0.25 ends at the known 0.5, so its novel start replaces it, while its trial record
    # keeps the endpoint 0.5. The second full record does not converge, so neither does the
    # combined record. A coordinate-only optimizer leaves convergence unreported.
    selection = _scripted_trials(sampler, outcomes, ledger=np.array([[0.5]]), allow_repeats=False)
    assert selection.trial_results is not None and selection.used_start_fallback is not None
    assert len(selection.trial_results) == 2
    assert_array_equal(selection.trial_results[0].designs, [[0.5]])
    assert_array_equal(selection.trial_results[1].designs, [[0.9]])
    assert [trial.converged for trial in selection.trial_results] == (
        [None, None] if coordinate_only else [True, False]
    )
    assert_array_equal(selection.used_start_fallback, [True, False])
    assert selection.optimizer_result is not None
    assert selection.optimizer_result.converged is (None if coordinate_only else False)

    repeated = _scripted_trials(sampler, outcomes, ledger=np.array([[0.5]]), allow_repeats=True)
    assert repeated.used_start_fallback is not None
    assert_array_equal(repeated.used_start_fallback, [False, False])

    if coordinate_only:
        # Both trials end at 0.9, so the second endpoint repeats the first in the same call, and
        # its novel start 0.75 replaces it.
        same_endpoint = (np.array([0.9]), -2.0)
        in_call = _scripted_trials(
            sampler, {0.25: same_endpoint, 0.75: same_endpoint}, ledger=None, allow_repeats=False
        )
        assert in_call.trial_results is not None and in_call.used_start_fallback is not None
        assert_array_equal(in_call.used_start_fallback, [False, True])
        assert_array_equal(in_call.trial_results[1].designs, [[0.9]])


@pytest.mark.parametrize("known_refinement", [False, True])
def test_regional_refinement_fallback_keeps_query_batches_within_the_trial_cap(
    known_refinement: bool,
) -> None:
    """Refined rows and start fallbacks keep predictor queries within the trial batch size."""

    class LimitedModel(CoordinateModel):
        """Coordinate model that rejects prediction queries over the two-row trial batch."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Reject queries over two rows; otherwise predict y = x."""
            if designs.shape[0] > 2:
                raise AssertionError("prediction query exceeded the trial batch")
            return super().predict(designs)

    outcomes = iter([0.5, 0.5] if known_refinement else [0.1, 0.9])

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return the next scripted refined point."""
        return np.array([next(outcomes)]), -1.0

    selected = sample_exploration_optimal_acquisition(
        LimitedModel().fit(np.array([[0.5]]), np.array([[0.5]])),
        Box([0], [1]),
        0,
        0.0,
        1.0,
        batch_trial_size=2,
        sampling_function=lambda *_: np.array([[0.25], [0.75]]),
        optimizer=optimizer,
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=False,
    ).designs
    assert selected.shape == (1, 1)
    assert np.all(Box([0], [1]).classify(selected)[0])
    assert abs(selected[0, 0] - 0.5) > 0.1


@pytest.mark.parametrize("sampler", [sample_limit_line_search, sample_exploration_line_search])
@pytest.mark.parametrize("allow_repeats", [False, True])
def test_regional_line_sampling_signals_exhaustion_and_preserves_repeat_mode(
    sampler: Callable[..., CandidateSelection], allow_repeats: bool
) -> None:
    """A known point domain gives no line design without repeats and the point with repeats."""
    selected = sampler(
        coordinate_model(0.5),
        Box([0.5], [0.5]),
        0,
        0.0,
        1.0,
        1,
        initial_point_selector=lambda *_: np.array([0]),
        direction_sampling_function=lambda *_: np.ones((1, 1)),
        evaluation_ledger=np.array([[0.5]]),
        allow_repeated_evaluations=allow_repeats,
    ).designs
    if allow_repeats:
        assert_allclose(selected, [[0.5]], atol=1e-12)
    else:
        assert selected.shape == (0, 1)


def test_two_ray_samplers_default_to_the_prediction_budget_of_one_pool() -> None:
    """Without a count, two-ray samplers predict at most the rows of one default pool."""
    counts: list[int] = []

    def directions(number: int, dimension: int, rng: np.random.Generator) -> FloatArray:
        """Record the ray count and return all-ones directions."""
        del rng
        counts.append(number)
        return np.ones((number, dimension))

    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    for sampler in (sample_limit_line_search, sample_exploration_line_search):
        sampler(model, UNIT_BOX, 0, 0.25, 0.75, direction_sampling_function=directions, rng=0)
    # One variable gives a default pool of 1,000,000 rows. One ray predicts at most 85 rows in
    # the limit search and 84 rows in the exploration search.
    assert counts == [default_candidate_count(1) // 85, default_candidate_count(1) // 84]
    assert counts == [11_764, 11_904]


def test_exploration_region_check_keeps_the_response_mean_of_a_custom_model() -> None:
    """The exploration region check uses a custom model's response mean, not its latent mean."""

    class TwoMeanModel:
        """Predict the response mean x and the latent mean x + 10."""

        design_samples = np.array([[0.0], [1.0]])
        measures = np.array([[0.0], [1.0]])

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the response mean x with deviation 0.1."""
            return Prediction(designs.copy(), np.full(designs.shape, 0.1), "response")

        def predict_latent_selected(self, designs: FloatArray, measure_index: int) -> Prediction:
            """Return the latent mean x + 10 with deviation 0.1."""
            del measure_index
            return Prediction(designs + 10.0, np.full(designs.shape, 0.1), "latent")

    def keep_start(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Return the start with its objective value."""
        del box, constraint, rng
        return start.copy(), float(objective(start[None, :])[0])

    # The kept start x = 0.3 lies in [0.2, 0.4] only by the response mean x.
    selection = sample_exploration_optimal_acquisition(
        TwoMeanModel(),
        UNIT_BOX,
        0,
        0.2,
        0.4,
        sampling_function=lambda box, count, rng: np.array([[0.3]]),
        batch_trial_size=1,
        optimizer=keep_start,
    )
    assert selection.used_region_fallback is False
    assert_array_equal(selection.is_in_requested_region, [True])


def test_exploration_constraint_predicts_again_for_a_callable_gp_basis() -> None:
    """A GP with a callable basis gets a new constraint prediction, not a stale objective one."""
    state = {"offset": 0.0}

    def shifting_basis(designs: FloatArray) -> FloatArray:
        """Return one constant basis column equal to 1 + offset."""
        return np.full((designs.shape[0], 1), 1.0 + state["offset"])

    x = np.linspace(0.0, 1.0, 5)[:, None]
    model = GaussianProcessSurrogate(
        basis=shifting_basis,
        length_scale=0.5,
        signal_standard_deviation=1.0,
        noise_standard_deviation=0.1,
        optimize_hyperparameters=False,
        kernel_candidates=None,
        basis_candidates=None,
    ).fit(x, np.ones((5, 1)))
    residuals: list[float] = []

    def change_the_basis_between_calls(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Evaluate the objective, change the basis offset, then evaluate the constraint."""
        del box, rng
        assert constraint is not None
        design = np.array([[0.5]])
        objective(design)
        state["offset"] = 3.0
        residuals.append(float(constraint(design)[0]))
        state["offset"] = 0.0
        return start.copy(), float(objective(start[None, :])[0])

    sample_exploration_optimal_acquisition(
        model,
        UNIT_BOX,
        0,
        0.0,
        2.0,
        sampling_function=lambda box, count, rng: np.array([[0.5]]),
        batch_trial_size=1,
        optimizer=change_the_basis_between_calls,
    )
    # The fit with offset 0 gives the trend coefficient 1. At offset 3, a new prediction has the
    # mean 4 and the residual +1 (deficit to [0, 2] per unit width). A stale prediction has the
    # mean 1 and the residual -0.5.
    assert_allclose(residuals, [1.0], rtol=1e-9)


def test_novelty_filter_removes_repeats_inside_one_batch() -> None:
    """Without repeats, the novelty filter keeps the first occurrence of each new batch row."""
    batch = np.array([[2.0], [1.0], [2.0], [3.0], [1.0]])
    assert_array_equal(_novel(batch, np.array([[3.0]])), [True, True, False, False, False])
    assert_array_equal(_novel(batch, None), [True] * 5)


def test_novelty_filter_compares_whole_rows_by_value() -> None:
    """The novelty filter compares whole rows by value, and -0.0 repeats 0.0."""
    batch = np.array(
        [
            [1.0, 0.0, 2.0],
            [1.0, 3.0, 2.0],
            [1.0, 4.0, 2.0],
            [1.0, -0.0, 2.0],
            [1.0, 3.0, -0.0],
            [1.0, 5.0, 2.0],
        ]
    )
    # The first column is constant, so it cannot decide any row. Row 3 repeats row 0 with a signed
    # zero, and row 4 repeats the first ledger row with a signed zero.
    ledger = np.array([[1.0, 3.0, 0.0], [7.0, 5.0, 2.0]])
    assert_array_equal(_novel(batch, ledger), [True, True, True, False, False, True])
    assert_array_equal(_novel(batch, np.empty((0, 3))), [True, True, True, False, True, True])
