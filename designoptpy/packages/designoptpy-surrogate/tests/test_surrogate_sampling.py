# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test random, line-search, and optimized candidate sampling for limits and exploration.

A coordinate model predicts each response equal to its design coordinate. Inclusive limit
boundaries and strict outside regions therefore give analytic selections.
Controlled samplers, direction samplers, and optimizers isolate each selection rule.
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
    """Retain observations and predict y = x in every output with unit uncertainty."""

    def __init__(self) -> None:
        """Initialize empty retained designs and measures without numerical fitting.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> CoordinateModel:
        """Retain the observations without numerical fitting.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        CoordinateModel
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first coordinate in each output column and unit deviation.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The first coordinate in each output column and unit deviation.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean))


def coordinate_model(*designs: float) -> CoordinateModel:
    """Fit the coordinate model to the given one-dimensional designs and responses.

    Parameters
    ----------
    *designs : float
        Finite real coordinates of the one-dimensional observations, in supplied order.

    Returns
    -------
    CoordinateModel
        First-coordinate predictor with the retained observations.
    """
    samples = np.array(designs, dtype=float)[:, None]
    return CoordinateModel().fit(samples, samples)


def first_point(available: int, count: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Select the first retained observation as every line-search start.

    Parameters
    ----------
    available : int
        Number of retained observations available as starts; this fixture always selects index zero.
    count : int
        Requested number of rows; positive unless the case explicitly checks an empty or invalid
        count.
    rng : np.random.Generator
        Caller-owned NumPy random generator; deterministic fixtures leave it unused.

    Returns
    -------
    NDArray[np.int64]
        ``np.zeros(count, dtype=np.int64)``.
    """
    del available, rng
    return np.zeros(count, dtype=np.int64)


def positive_direction(count: int, dimension: int, rng: np.random.Generator) -> FloatArray:
    """Return the all-ones search direction.

    Parameters
    ----------
    count : int
        Requested number of rows; positive unless the case explicitly checks an empty or invalid
        count.
    dimension : int
        Positive number of design coordinates supported by the controlled fixture.
    rng : np.random.Generator
        Caller-owned NumPy random generator; deterministic fixtures leave it unused.

    Returns
    -------
    FloatArray
        ``np.ones((count, dimension))``.
    """
    del rng
    return np.ones((count, dimension))


def test_random_limit_and_exploration_routes_cover_regions_and_options() -> None:
    """Random routes honor counts and vector limits for both outside regions.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent random regional routes from ignoring candidate counts, vector limits, or
    cutoff validation.
    """
    model = coordinate_model(0.0, 0.5, 1.0)
    candidates = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])
    requested_counts: list[int] = []

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Record the requested pool size and copy the controlled one-dimensional candidates.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        FloatArray
            ``candidates.copy()``.
        """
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
    """Exploration ranks eligible candidates by their nearest-observation distance.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Maximin selects the largest such distance. The distances for 0.25 and 0.4 are 0.25 and 0.1,
    respectively. Both candidates lie inside the requested response interval.

    Regression: Prevent random exploration from selecting a nearer observation instead of the
    maximin regional candidate.
    """
    selected = sample_exploration_random(
        coordinate_model(0.0, 0.5, 1.0),
        UNIT_BOX,
        0,
        0.2,
        0.45,
        2,
        sampling_function=lambda box, count, rng: np.array([[0.25], [0.4]]),
        region_growth_rate=1.0,
    ).designs
    assert_allclose(selected, [[0.25]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("function", [sample_limit_random, sample_exploration_random])
def test_random_routes_retain_the_candidate_closest_to_unreached_limits(
    function: Callable[..., CandidateSelection],
) -> None:
    """Random routes retain a useful proposal when no regional candidate exists.

    Parameters
    ----------
    function : Callable[..., CandidateSelection]
        Case value: ``sample_limit_random``, ``sample_exploration_random``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Responses 0.4 and 0.95 lie outside the requested interval [0.6, 0.8]. Their nearest-boundary
    distances are 0.2 and 0.15, respectively. Neither meets the limit route's default maximum cutoff
    of 0.1. Both routes therefore retain 0.95 as the closest predicted-region candidate. This
    fallback does not guarantee region membership.

    Regression: Prevent an empty predicted region from discarding the closest useful random
    fallback.
    """
    selected = function(
        coordinate_model(0.0, 0.5, 1.0),
        UNIT_BOX,
        0,
        0.6,
        0.8,
        2,
        sampling_function=lambda box, count, rng: np.array([[0.4], [0.95]]),
        region_growth_rate=1.0,
    ).designs
    assert_allclose(selected, [[0.95]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("function", [sample_limit_random, sample_exploration_random])
def test_random_sampling_is_reproducible_for_integer_and_mapping_counts(
    function: Callable[..., CandidateSelection],
) -> None:
    """Equal generator seeds reproduce samples for both accepted count forms.

    Parameters
    ----------
    function : Callable[..., CandidateSelection]
        Case value: ``sample_limit_random``, ``sample_exploration_random``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent accepted candidate-count forms from changing seeded random samples.
    """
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
    """All random and ray routes bound new proposals from exterior historical seeds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The limit request selects the exterior lower observation. Exploration selects the exterior upper
    observation. Projected bounds and starts permit bounded work while the original observations
    retain their coordinate and response meaning.

    Regression: Prevent narrowed sampling domains from changing historical observations or
    emitting exterior proposals.
    """
    model = coordinate_model(0.0, 1.0)
    box = Box([0.25], [0.75])
    random_options = {"rng": np.random.default_rng(41)}
    line_options = {
        "initial_point_selector": first_point,
        "direction_sampling_function": positive_direction,
        "max_line_search_iterations": 15,
        "rng": np.random.default_rng(42),
    }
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
    """A positive ray from x = 0 reaches a response limit, 0.25 or 0.75.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent line sampling from missing a reachable analytic response boundary.
    """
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
    """A ray that ends at the box faces returns a design inside the box.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The limits hold every prediction, so both rays end at the box-boundary step. For this
    start and direction, ``start + step * direction`` rounds one unit in the last place past
    a face on both rays.

    Regression: Prevent the line-search limit sampler from returning a design just outside
    the box, which made top-down training stop with "regional sampling returned invalid
    designs".
    """
    box = Box(np.full(2, -6.0), np.full(2, 6.0))
    samples = np.array([[0.1, 0.1]])
    model = CoordinateModel().fit(samples, samples[:, :1])

    def fixed_direction(count: int, dimension: int, rng: np.random.Generator) -> FloatArray:
        """Return the direction (-20, -21) on every row.

        Parameters
        ----------
        count : int
            Number of rays.
        dimension : int
            Number of design coordinates; this fixture supports two.
        rng : np.random.Generator
            Caller-owned NumPy random generator; this fixture leaves it unused.

        Returns
        -------
        FloatArray
            Array of shape (count, 2) with (-20, -21) in every row.
        """
        del dimension, rng
        return np.tile([-20.0, -21.0], (count, 1))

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
    """A chord from 1e308 to -1e308 returns its interpolated point, not a box face.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every prediction lies in the requested interval, so the chord spans the whole box
    ``[-1e308, 1e308]``. Its width 2e308 exceeds the float64 range. With the first draw ``t``
    of seed 0, the chord point is ``(1 - t) * 1e308 + t * (-1e308)``, about -2.739e307.

    Regression: Prevent the overflowing difference ``second - first`` from giving an
    infinite chord point that the box clip then hides as the face -1e308.
    """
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
    """Interval, upper exterior, and lower exterior requests give designs in their regions.

    Parameters
    ----------
    lower : float | None
        Case value: ``0.25``, ``None``.
    upper : float | None
        Case value: ``0.75``, ``None``.
    inside : Callable[[float], bool]
        Case value: ``lambda value: 0.25 <= value <= 0.75``, ``lambda value: value > 0.75``,
        ``lambda value: value < 0.25``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Integer and mapping count forms give the same seeded result.

    Regression: Prevent ray exploration from selecting the wrong interval or exterior region.
    """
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
    """Optimal routes prefer regional candidates and retain a fallback when none qualify.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    If any candidate meets the predicted region, exclude violating candidates. If all candidates
    violate it, retain the bounded candidate with the largest acquisition. Predicted-region
    membership is a preference, not a guaranteed result.

    Regression: Prevent optimal sampling from dropping callback options or preferring fallback
    over regional members.
    """
    model = coordinate_model(0.0, 0.5, 1.0)
    received: list[tuple[float, FloatArray, FloatArray]] = []

    def acquisition(
        prediction: Prediction, lower: FloatArray, upper: FloatArray, factor: float
    ) -> FloatArray:
        """Record the exploration factor and limits, then rank designs by their predicted means.

        Parameters
        ----------
        prediction : Prediction
            Mean matrix and optional standard-deviation matrix supplied to acquisition.
        lower : FloatArray
            Lower response bound or per-output bound vector; None or negative infinity disables it.
        upper : FloatArray
            Upper response bound or per-output bound vector; None or positive infinity disables it.
        factor : float
            Nonnegative factor multiplying predictive deviation in acquisition scoring.

        Returns
        -------
        FloatArray
            ``prediction.mean[:, 0]``.
        """
        received.append((factor, lower, upper))
        return prediction.mean[:, 0]

    def optimizer(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Keep the start and return its negative acquisition, or negative coordinate for
        constrained requests.

        Parameters
        ----------
        objective : Callable[[FloatArray], FloatArray]
            Optimizer objective with the input and output types shown in its callable annotation.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : FloatArray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[FloatArray], FloatArray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        tuple[FloatArray, float]
            ``(start.copy(), -float(start[0]))``.
        """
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
        """Select one candidate for the predicted interval [0.4, 0.6] from the supplied starts.

        Parameters
        ----------
        starts : FloatArray
            Finite real coordinate matrix containing one optimizer start per row.

        Returns
        -------
        CandidateSelection
            Select one candidate for the predicted interval [0.4, 0.6] from the supplied starts.
        """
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
    """A prediction equal to a one-sided limit satisfies that limit, so it is not in the region.

    Parameters
    ----------
    lower : float | None
        Case value: ``0.25``, ``None``.
    upper : float | None
        Case value: ``None``, ``0.75``.
    boundary : float
        Case value: ``0.25``, ``0.75``.
    interior : float
        Case value: ``0.1``, ``0.9``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A request with only a lower limit asks for predictions strictly below it; a request with only an
    upper limit asks for predictions strictly above it. The coordinate model predicts y = x. The
    optimizer keeps each start and gives the boundary design the better objective -1 and the
    interior design -0.5. The strict post-check removes the boundary design from the ranking, so the
    interior design is selected. A boundary design alone is a fallback outside the region.

    Regression: Prevent a one-sided boundary point from being labeled as a strict exterior-region
    member.
    """
    model = coordinate_model(0.0, 0.5, 1.0)

    def optimizer(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Keep the start and assign the boundary objective -1, or the interior objective -0.5.

        Parameters
        ----------
        objective : Callable[[FloatArray], FloatArray]
            Optimizer objective with the input and output types shown in its callable annotation.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : FloatArray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[FloatArray], FloatArray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        tuple[FloatArray, float]
            ``(start.copy(), -1.0 if float(start[0]) == boundary else -0.5)``, using the controlled
            values described above.
        """
        del objective, box, constraint, rng
        return start.copy(), -1.0 if float(start[0]) == boundary else -0.5

    def explore(starts: FloatArray) -> CandidateSelection:
        """Run controlled exploration for the selected strict exterior response region.

        Parameters
        ----------
        starts : FloatArray
            Finite real coordinate matrix containing one optimizer start per row.

        Returns
        -------
        CandidateSelection
            Run controlled exploration for the selected strict exterior response region.
        """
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

    member = explore(np.array([[boundary], [interior]]))
    assert_allclose(member.designs, [[interior]], rtol=0.0, atol=1e-12)
    assert member.used_region_fallback is False
    assert np.all(member.is_in_requested_region)
    alone = explore(np.array([[boundary]]))
    assert_allclose(alone.designs, [[boundary]], rtol=0.0, atol=1e-12)
    assert alone.used_region_fallback is True
    assert not np.any(alone.is_in_requested_region)


def test_optimal_exploration_without_limits_raises_before_sampling() -> None:
    """A request without any limit has no region, so it raises before any sampling work.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent missing exploration limits from reaching sampling work.
    """

    def sampler(box: Box, count: int, rng: np.random.Generator) -> Never:
        """Raise AssertionError if a missing-region request reaches sampling.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        Never
            Does not return. Raises AssertionError when invoked.

        Raises
        ------
        AssertionError
            The deliberate failure occurs whenever this callback is invoked.
        """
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
    """Only a positive integer count, directly or in a mapping, is accepted.

    Parameters
    ----------
    count : int | float | dict[str, str]
        Case value: ``0``, ``-1``, ``1.5``, ``np.inf``, ``np.nan``, ``{'NumberOfCandidates':
        'three'}``.
    error : type[Exception]
        Case value: ``ValueError``, ``TypeError``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A count of the wrong type raises TypeError. An integer below one raises ValueError.

    Regression: Prevent malformed candidate counts from being silently coerced to valid pool
    sizes.
    """
    with pytest.raises(error, match="NumberOfCandidates"):
        sample_exploration_line_search(
            coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 0.25, 0.75, count
        )


@pytest.mark.parametrize(
    ("dimension", "count"), [(1, 1_000_000), (15, 1_000_000), (16, 958_698), (20, 789_516)]
)
def test_default_candidate_count_follows_the_dimension_rule(dimension: int, count: int) -> None:
    """The default pool is min(1_000_000, floor(53_687_091 / (3 * d + 8))) rows.

    Parameters
    ----------
    dimension : int
        Case value: ``1``, ``15``, ``16``, ``20``.
    count : int
        Case value: ``1000000``, ``958698``, ``789516``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    For d = 16 and d = 20 the divisors are 56 and 68, which give 958_698 and 789_516.

    Regression: Prevent the automatic candidate count from differing from the documented
    memory rule.
    """
    assert default_candidate_count(dimension) == count


def test_default_candidate_count_rejects_a_dimension_below_one() -> None:
    """A design space needs at least one variable.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a zero-dimensional design space from receiving a candidate pool.
    """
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
    """A mapping without the route's required field names that field.

    Parameters
    ----------
    function : Callable[..., CandidateSelection]
        Case value: ``sample_exploration_random``, ``sample_exploration_line_search``,
        ``sample_limit_optimal_acquisition``.
    token : str
        Case value: ``'NumberOfCandidates'``, ``'ExplorationFactor'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent incomplete sampling option mappings from bypassing required-field
    validation.
    """
    with pytest.raises(ValueError, match=token):
        function(coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 0.0, 1.0, {"WrongField": 1})


def test_sampling_rejects_reversed_limits_and_unfitted_models() -> None:
    """Reversed limits and a model without training data fail before sampling.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent reversed limits or unfitted models from reaching regional sampling.
    """
    with pytest.raises(ValueError, match="must not exceed"):
        sample_limit_random(coordinate_model(0.0, 0.5, 1.0), UNIT_BOX, 0, 2.0, 1.0, 1)
    with pytest.raises(ValueError, match="fitted training data"):
        sample_limit_random(CoordinateModel(), UNIT_BOX, 0, 0.0, 1.0, 1)


def test_low_level_sampling_callbacks_receive_all_option_mappings() -> None:
    """Random, ray, acquisition, and optimizer callbacks receive their configured options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent low-level sampler, selector, direction, acquisition, or optimizer options
    from being dropped.
    """
    model = coordinate_model(0.0, 0.5, 1.0)
    calls: list[tuple[str, int]] = []

    def sampler(box: Box, count: int, rng: np.random.Generator, *, sample_token: int) -> FloatArray:
        """Record the sampler token and return equally spaced rows across the one-dimensional box.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        sample_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``np.linspace(box.lower[0], box.upper[0], count)[:, None]``, using the controlled values
            described above.
        """
        calls.append(("sample", sample_token))
        return np.linspace(box.lower[0], box.upper[0], count)[:, None]

    def selector(
        available: int, count: int, rng: np.random.Generator, *, selector_token: int
    ) -> NDArray[np.int64]:
        """Record the selector token and use the first observation for every start.

        Parameters
        ----------
        available : int
            Number of retained observations available as starts; this fixture always selects index
            zero.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        selector_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        NDArray[np.int64]
            ``np.zeros(count, dtype=np.int64)``.
        """
        calls.append(("selector", selector_token))
        return np.zeros(count, dtype=np.int64)

    def directions(
        count: int, dimension: int, rng: np.random.Generator, *, direction_token: int
    ) -> FloatArray:
        """Record the direction token and return one all-ones direction per requested row.

        Parameters
        ----------
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        dimension : int
            Positive number of design coordinates supported by the controlled fixture.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        direction_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``np.ones((count, dimension))``.
        """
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
        """Record the acquisition token and use the first predicted output as each row's score.

        Parameters
        ----------
        prediction : Prediction
            Mean matrix and optional standard-deviation matrix supplied to acquisition.
        lower : FloatArray
            Lower response bound or per-output bound vector; None or negative infinity disables it.
        upper : FloatArray
            Upper response bound or per-output bound vector; None or positive infinity disables it.
        factor : float
            Nonnegative factor multiplying predictive deviation in acquisition scoring.
        acquisition_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``prediction.mean[:, 0]``.
        """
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
        """Record the optimizer token and return the start with its negative acquisition score.

        Parameters
        ----------
        objective : Callable[[FloatArray], FloatArray]
            Optimizer objective with the input and output types shown in its callable annotation.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : FloatArray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[FloatArray], FloatArray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        optimizer_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        tuple[FloatArray, float]
            ``(start.copy(), -float(objective(start[None, :])[0]))``, using the controlled values
            described above.
        """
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
    """Optimizers cannot return outside designs or not a number (NaN) objectives.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_optimal_acquisition``,
        ``sample_exploration_optimal_acquisition``.
    point : np.ndarray
        Case value: ``np.array([2.0])``, ``np.array([0.5])``.
    value : float
        Case value: ``0.0``, ``np.nan``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid optimizer coordinates or objectives from becoming selected
    candidates.
    """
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
    """Selecting one Gaussian process (GP) output passes its latent deviation to the acquisition.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With unit signal variance and noise variance 0.25, the latent variance at the single observation
    is 1 - 1 / 1.25 = 0.2. With factor 2 and response limits [0, 1] at mean 0, the margin is 2 *
    sqrt(0.2) - 0 = 0.894.

    Regression: Prevent output selection from losing named latent uncertainty in Gaussian-process
    acquisition.
    """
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
        """Record acquisition at the start and return unchanged coordinates with the negated score.

        Parameters
        ----------
        acquisition : Callable[[np.ndarray], np.ndarray]
            Callback that returns one acquisition score per design row.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : np.ndarray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[np.ndarray], np.ndarray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        **options : object
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        tuple[np.ndarray, float]
            ``(start.copy(), -score)``.
        """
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
    assert_allclose(scores, [0.8944271909999159], atol=1e-12)


@pytest.mark.parametrize("route", ["limit", "exploration"])
def test_standalone_gp_acquisition_uses_named_latent_uncertainty(route: str) -> None:
    """Direct samplers consume latent Gaussian process (GP) deviations despite the public response
    default.

    Parameters
    ----------
    route : str
        Case value: ``'limit'``, ``'exploration'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The response variance exceeds the latent variance by the noise variance 0.25.

    Regression: Prevent standalone Gaussian-process samplers from using noisy response deviation
    for acquisition.
    """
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
        """Record the consumed uncertainty quantity and return its deviations.

        Parameters
        ----------
        prediction : Prediction
            Mean matrix and optional standard-deviation matrix supplied to acquisition.
        lower : np.ndarray
            Lower response bound or per-output bound vector; None or negative infinity disables it.
        upper : np.ndarray
            Upper response bound or per-output bound vector; None or positive infinity disables it.
        factor : float
            Nonnegative factor multiplying predictive deviation in acquisition scoring.

        Returns
        -------
        np.ndarray
            ``prediction.standard_deviation[:, 0]``.
        """
        captured.append(prediction)
        return prediction.standard_deviation[:, 0]

    def optimize(
        acquisition: Callable[[np.ndarray], np.ndarray],
        box: Box,
        start: np.ndarray,
        constraint: Callable[[np.ndarray], np.ndarray] | None,
        rng: np.random.Generator,
    ) -> AcquisitionOptimizationResult:
        """Evaluate the start and preserve its usable bounded coordinates.

        Parameters
        ----------
        acquisition : Callable[[np.ndarray], np.ndarray]
            Callback that returns one acquisition score per design row.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : np.ndarray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[np.ndarray], np.ndarray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        AcquisitionOptimizationResult
            ``AcquisitionOptimizationResult(start[None, :], -score, True, 'converged', 1, 0)``.
        """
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
    assert np.all(Box([0.0], [1.0]).classify(result)[0])
    assert all(prediction.uncertainty_kind == "latent" for prediction in captured)
    deviations = np.vstack([prediction.standard_deviation for prediction in captured])
    assert_allclose(
        model.predict(starts).standard_deviation ** 2 - deviations**2, [[0.25], [0.25]], atol=1e-12
    )


def test_line_sampler_rejects_complex_direction_before_casting() -> None:
    """Discarding imaginary direction coordinates cannot conceal invalid input.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex directions from losing their imaginary coordinates during
    conversion.
    """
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
    """Finite extreme direction magnitudes retain the same normalized rays.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent extreme finite direction scaling from changing normalized boundary-search
    coordinates.
    """
    model = LinearSurrogate().fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0], [1.0]]))

    def candidate(scale: float) -> np.ndarray:
        """Find a unit-box response boundary along a direction with the supplied positive magnitude.

        Parameters
        ----------
        scale : float
            Positive coordinate or response scale used by the stated numerical fixture.

        Returns
        -------
        np.ndarray
            Find a unit-box response boundary along a direction with the supplied positive
            magnitude.
        """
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
    """A known boundary candidate cannot hide the available novel regional candidate.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_random``, ``sample_exploration_random``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent known regional winners from hiding available novel random candidates.
    """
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
    """Both random samplers report the drawn pool size and the rows left after the filter.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_random``, ``sample_exploration_random``.
    ledger : FloatArray
        Known designs passed as the evaluation ledger.
    allow_repeats : bool
        Repetition policy of the call.
    expected_novel : int
        Pool rows that the novelty filter keeps.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixed pool is ``0.5, 0.25, 0.25``. With the ledger ``0.5`` and repeats off, the
    filter removes the known row and the second copy of ``0.25``, so one row is left.
    With repeats allowed, the filter removes nothing. With the ledger ``0.5, 0.25``, every
    pool row is known, so the selection is empty and reports zero novel rows.

    Regression: Prevent missing pool counts, and prevent a novel count taken before the
    removal of repeated rows inside the pool.
    """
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
    """When refinement collapses onto a known point, a novel original start remains eligible.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_optimal_acquisition``,
        ``sample_exploration_optimal_acquisition``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent known optimized refinements from erasing eligible novel original starts.
    """

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return a known coordinate with a high reported optimizer gain.

        Parameters
        ----------
        *_ : object
            Unused protocol arguments; the deliberate fixture does not inspect their values.
        **__ : object
            Unused keyword protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        tuple[FloatArray, float]
            ``(np.array([0.5]), -10.0)``.
        """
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
    """Run an optimal-acquisition sampler whose optimizer returns a fixed endpoint per start.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        ``sample_limit_optimal_acquisition`` or ``sample_exploration_optimal_acquisition``.
    outcomes : Mapping[float, _TrialOutcome]
        Optimizer output for the start ``0.25`` and for the start ``0.75``: a full record
        or a coordinate-only ``(design, objective)`` pair.
    ledger : FloatArray or None
        Evaluation ledger of the call.
    allow_repeats : bool
        Repetition policy of the call.

    Returns
    -------
    CandidateSelection
        Selection of a two-trial call on ``[0, 1]`` with the region limits ``0`` and ``1``.
    """

    def optimizer(
        acquisition: object, design_space: Box, start: FloatArray, *_: object, **__: object
    ) -> _TrialOutcome:
        """Return the scripted endpoint of one start.

        Parameters
        ----------
        acquisition : object
            Unused acquisition callback.
        design_space : Box
            Unused bounds of the trial.
        start : FloatArray
            Trial start; its coordinate selects the scripted outcome.
        *_ : object
            Unused constraint and generator.
        **__ : object
            Unused optimizer options.

        Returns
        -------
        _TrialOutcome
            ``outcomes[start[0]]``.
        """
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
    """Each trial keeps its own optimizer evidence, and the record names the replaced trials.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_optimal_acquisition``,
        ``sample_exploration_optimal_acquisition``.
    coordinate_only : bool
        False: the optimizer returns full records. True: it returns only a design and an
        objective, so the per-trial evidence is unreported.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The start ``0.25`` ends at the known design ``0.5`` and the start ``0.75`` ends at the
    novel design ``0.9``. With repeats off, the start ``0.25`` is novel and replaces the
    known endpoint, so the mask is ``[True, False]``, while the first trial record still
    holds the endpoint ``0.5``. The second full record reports nonconvergence, so the
    combined record keeps ``converged=False``. With repeats allowed, nothing is replaced.
    When both trials end at ``0.9`` with an empty ledger, the second endpoint repeats the
    first, and its novel start ``0.75`` replaces it: the mask is ``[False, True]``.

    Regression: Prevent the loss of per-trial evidence, a trial record that describes the
    replacing start, an unreported replacement, and the loss of the in-call repeat part of
    the start replacement rule.
    """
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
    """Novel optimized rows and per-trial start fallbacks stay within the trial batch size.

    Parameters
    ----------
    known_refinement : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent refinement fallbacks from issuing predictor queries larger than the
    configured trial batch.
    """

    class LimitedModel(CoordinateModel):
        """Accept prediction batches within the two-row trial batch."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Reject oversized consumer queries and otherwise return analytic predictions.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Reject oversized consumer queries and otherwise return analytic predictions.
            """
            if designs.shape[0] > 2:
                raise AssertionError("prediction query exceeded the trial batch")
            return super().predict(designs)

    outcomes = iter([0.5, 0.5] if known_refinement else [0.1, 0.9])

    def optimizer(*_: object, **__: object) -> tuple[FloatArray, float]:
        """Return known or novel refined points without hidden prediction work.

        Parameters
        ----------
        *_ : object
            Unused protocol arguments; the deliberate fixture does not inspect their values.
        **__ : object
            Unused keyword protocol arguments; the deliberate fixture does not inspect their values.

        Returns
        -------
        tuple[FloatArray, float]
            ``(np.array([next(outcomes)]), -1.0)``.
        """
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
    """A point domain is empty under novelty suppression and remains selectable in repeat mode.

    Parameters
    ----------
    sampler : Callable[..., CandidateSelection]
        Case value: ``sample_limit_line_search``, ``sample_exploration_line_search``.
    allow_repeats : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent novelty suppression from returning known point-domain designs or disabling
    explicit repeat mode.
    """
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
    """Without a count, the limit and exploration searches draw 11,764 and 11,904 rays.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The two-ray samplers drew one ray per candidate of a random pool, so one
    default call predicted up to 85 times the rows of a default random pool.

    One design variable gives the default pool of 1,000,000 candidates. One ray predicts
    at most 85 rows in the limit search and 84 rows in the exploration search, and the
    floors of 1,000,000 / 85 and 1,000,000 / 84 are 11,764 and 11,904.
    """
    counts: list[int] = []

    def directions(number: int, dimension: int, rng: np.random.Generator) -> FloatArray:
        """Record the ray count and return unit directions.

        Parameters
        ----------
        number : int
            Requested number of directions.
        dimension : int
            Design dimension.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        FloatArray
            ``number`` rows of ones.
        """
        del rng
        counts.append(number)
        return np.ones((number, dimension))

    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    for sampler in (sample_limit_line_search, sample_exploration_line_search):
        sampler(model, UNIT_BOX, 0, 0.25, 0.75, direction_sampling_function=directions, rng=0)
    assert counts == [default_candidate_count(1) // 85, default_candidate_count(1) // 84]
    assert counts == [11_764, 11_904]


def test_exploration_region_check_keeps_the_response_mean_of_a_custom_model() -> None:
    """A custom model whose latent mean differs keeps its response mean in the region check.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The constrained exploration sampler shared the latent prediction of the
    objective with the constraint and the region check for a model that is not the
    built-in Gaussian process.

    The response mean is x and the latent mean is x + 10. The kept start x = 0.3 lies in
    the region [0.2, 0.4] only by the response mean.
    """

    class TwoMeanModel:
        """Predict the response mean x and the latent mean x + 10."""

        design_samples = np.array([[0.0], [1.0]])
        measures = np.array([[0.0], [1.0]])

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the response mean x with deviation 0.1.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Mean ``designs`` and deviation 0.1.
            """
            return Prediction(designs.copy(), np.full(designs.shape, 0.1), "response")

        def predict_latent_selected(self, designs: FloatArray, measure_index: int) -> Prediction:
            """Return the latent mean x + 10 with deviation 0.1.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : int
                Zero-based output; the model has one output.

            Returns
            -------
            Prediction
                Mean ``designs + 10`` and deviation 0.1.
            """
            del measure_index
            return Prediction(designs + 10.0, np.full(designs.shape, 0.1), "latent")

    def keep_start(
        objective: Callable[[FloatArray], FloatArray],
        box: Box,
        start: FloatArray,
        constraint: Callable[[FloatArray], FloatArray] | None,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, float]:
        """Return the start with the objective value of the sampler.

        Parameters
        ----------
        objective : Callable[[FloatArray], FloatArray]
            Optimizer objective with the input and output types shown in its callable annotation.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : FloatArray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[FloatArray], FloatArray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        tuple[FloatArray, float]
            The unchanged start and its objective value.
        """
        del box, constraint, rng
        return start.copy(), float(objective(start[None, :])[0])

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
    """A GP with a callable basis gets a new constraint prediction at an objective design.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: The constrained exploration sampler reused the stored objective
    prediction for every exact built-in GP, so a callable basis whose value changed between
    the two calls gave a stale constraint value.

    The basis returns ``1 + offset``. The fit has unit responses and offset 0, so the
    trend coefficient is 1. The optimizer evaluates the objective at ``x = 0.5``, sets the
    offset to 3, and evaluates the constraint at the same design. The residual is the
    deficit to the region ``[0, 2]`` in units of its width. A new prediction has the mean 4
    and the residual ``+1``. The stored prediction has the mean 1 and the residual ``-0.5``.
    """
    state = {"offset": 0.0}

    def shifting_basis(designs: FloatArray) -> FloatArray:
        """Return one constant basis column with the value ``1 + offset``.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            Column of shape ``(n_samples, 1)`` filled with ``1 + offset``.
        """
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
        """Evaluate the objective, change the basis value, then evaluate the constraint.

        Parameters
        ----------
        objective : Callable[[FloatArray], FloatArray]
            Optimizer objective with the input and output types shown in its callable annotation.
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        start : FloatArray
            Finite real coordinate vector for one optimizer start.
        constraint : Callable[[FloatArray], FloatArray] | None
            Optional per-row constraint callback; a nonpositive residual denotes satisfaction.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        tuple[FloatArray, float]
            The unchanged start and its objective value with the original basis.
        """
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
    assert_allclose(residuals, [1.0], rtol=1e-9)


def test_novelty_filter_removes_repeats_inside_one_batch() -> None:
    """Without repeats allowed, a batch keeps the first occurrence of each new row, in order.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: Only rows of the ledger were removed, so one batch could spend two expensive
    evaluations on one design.
    """
    batch = np.array([[2.0], [1.0], [2.0], [3.0], [1.0]])
    assert_array_equal(_novel(batch, np.array([[3.0]])), [True, True, False, False, False])
    assert_array_equal(_novel(batch, None), [True] * 5)


def test_novelty_filter_compares_whole_rows_by_value() -> None:
    """Rows that share some coordinates stay distinct, and ``-0.0`` repeats ``0.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Regression: A coordinate prefilter of the exact-repeat test dropped a repeat, kept a
    later copy, or treated rows with an equal first coordinate as equal.

    The first column is constant, so the first column alone cannot decide any row. Rows 0
    and 2 differ only in the second column. Row 3 repeats row 0 with signed zeros, and row
    4 repeats the ledger row with a signed zero.
    """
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
    ledger = np.array([[1.0, 3.0, 0.0], [7.0, 5.0, 2.0]])
    assert_array_equal(_novel(batch, ledger), [True, True, True, False, False, True])
    assert_array_equal(_novel(batch, np.empty((0, 3))), [True, True, True, False, True, True])
