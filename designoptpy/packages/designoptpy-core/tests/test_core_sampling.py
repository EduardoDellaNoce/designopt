# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check full-factorial, random, Latin-hypercube, and hit-and-run sampling.

Seeded generators give reproducible draws. Box membership, stratum occupancy, and region
predicates are invariants that every accepted sample must satisfy.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import pdist

from designoptpy.core.geometry import Box
from designoptpy.core.sampling import (
    HitAndRunOptions,
    LatinHypercubeBackendOptions,
    RandomBackendOptions,
    copy_generator,
    full_factorial_sample,
    latin_hypercube_sample,
    point_hit_and_run_sample,
    random_sample,
)

_UNIT_BOX = Box(np.zeros(2), np.ones(2))
_STOCHASTIC_SAMPLERS = (random_sample, latin_hypercube_sample, point_hit_and_run_sample)


def test_full_factorial_first_dimension_changes_fastest() -> None:
    """Check full factorial first dimension changes fastest.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The unit-square vertices enumerate the first coordinate before the second.

    Regression: Full-factorial output must not reverse its documented coordinate traversal.
    """
    sample = full_factorial_sample(_UNIT_BOX, 4)
    assert_allclose(sample, [[0, 0], [1, 0], [0, 1], [1, 1]])


def test_full_factorial_condensed_levels_avoid_boundaries() -> None:
    """Check full factorial condensed levels avoid boundaries.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Two condensed levels lie at one third and two thirds of each side.

    Regression: Condensed sampling must not place levels on box boundaries.
    """
    box = Box(np.array([-1.0, 10.0]), np.array([1.0, 20.0]))
    sample = full_factorial_sample(box, 4, condensed=True)
    assert_allclose(
        sorted(map(tuple, sample)),
        [
            [-1.0 / 3.0, 40.0 / 3.0],
            [-1.0 / 3.0, 50.0 / 3.0],
            [1.0 / 3.0, 40.0 / 3.0],
            [1.0 / 3.0, 50.0 / 3.0],
        ],
        atol=1e-12,
    )


def test_seeded_random_sample_is_reproducible_and_inside_the_box() -> None:
    """Check seeded random sample is reproducible and inside the box.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Affine scaling of uniform draws maps ten two-dimensional samples into the stated box.

    Regression: Equal random seeds must reproduce feasible samples with the requested shape.
    """
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    first = random_sample(box, 10, rng=np.random.default_rng(123))
    second = random_sample(box, 10, rng=np.random.default_rng(123))
    assert first.shape == (10, 2)
    assert np.all(box.classify(first)[0])
    assert_allclose(first, second)


def test_random_rejection_keeps_only_region_points() -> None:
    """Check random rejection keeps only region points.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The unit-square constraint x + y <= 1 defines the accepted triangle; every returned row must
    satisfy both constraints.

    Regression: Rejection sampling must not return points outside the requested triangular region.
    """
    sample = random_sample(
        _UNIT_BOX,
        20,
        rng=np.random.default_rng(4),
        region_criterion=lambda points: np.sum(points, axis=1) <= 1.0,
    )
    assert sample.shape == (20, 2)
    assert np.all(_UNIT_BOX.classify(sample)[0])
    assert np.all(np.sum(sample, axis=1) <= 1.0)


@pytest.mark.parametrize("sampler", [random_sample, latin_hypercube_sample])
def test_proposal_limit_bounds_region_criterion_evaluations_exactly(
    sampler: Callable[..., np.ndarray],
) -> None:
    """Check proposal limit bounds region criterion evaluations exactly.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The limit 7 for four rows allows one batch of four rows and one batch of three rows.

    The criterion rejects every row, so the sample cannot fill before the limit is spent.

    Regression: A proposal budget must not allow an oversized final predicate batch.
    """
    evaluated_rows: list[int] = []

    def reject_every_row(points: np.ndarray) -> np.ndarray:
        """Reject each proposal and record the evaluated batch size.

        Parameters
        ----------
        points : numpy.ndarray
            Finite proposal matrix with one design per row.

        Returns
        -------
        numpy.ndarray
            Boolean vector with one false label per proposal.

        Notes
        -----
        Counting rows makes any proposal-budget overshoot observable.
        """
        evaluated_rows.append(points.shape[0])
        return np.zeros(points.shape[0], dtype=bool)

    with pytest.raises(RuntimeError, match="proposal limit reached"):
        sampler(
            _UNIT_BOX,
            4,
            rng=np.random.default_rng(5),
            region_criterion=reject_every_row,
            max_proposals=7,
        )
    assert evaluated_rows == [4, 3]


def test_adaptive_batch_size_sizes_later_random_batches_by_the_remaining_need() -> None:
    """Check that ``adaptive_batch_size`` sizes later batches and keeps the returned rows.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The criterion ``x <= 0.9`` accepts about 90 percent of the unit square. Both calls draw
    the first batch of 50 rows from the same seed, so the test recomputes its accepted count
    ``a``. The second adaptive batch then holds ``ceil((50 - a) * 50 / a)`` rows instead of 50.
    The draws form one sequence in both calls, and both return its first 50 accepted rows, so
    the returned rows are equal.

    Regression: ``adaptive_batch_size`` draws full later batches, sizes them by another rule,
    or changes the returned rows of a criterion that labels each row on its own.
    """
    evaluated_rows: dict[bool, list[int]] = {False: [], True: []}
    results: dict[bool, np.ndarray] = {}
    for adaptive in (False, True):

        def accept_most_rows(points: np.ndarray, adaptive: bool = adaptive) -> np.ndarray:
            """Accept the rows with a first coordinate of at most 0.9 and record the batch.

            Parameters
            ----------
            points : numpy.ndarray
                Finite proposal matrix with one design per row in the unit square.
            adaptive : bool
                Option value of the call that owns this record.

            Returns
            -------
            numpy.ndarray
                One Boolean label per proposal.
            """
            evaluated_rows[adaptive].append(points.shape[0])
            return points[:, 0] <= 0.9

        results[adaptive] = random_sample(
            _UNIT_BOX,
            50,
            rng=np.random.default_rng(8),
            region_criterion=accept_most_rows,
            adaptive_batch_size=adaptive,
        )
    first_accepted = int(np.count_nonzero(np.random.default_rng(8).random((50, 2))[:, 0] <= 0.9))
    expected_second = -(-(50 - first_accepted) * 50 // first_accepted)
    assert evaluated_rows[False] == [50, 50]
    assert evaluated_rows[True][:2] == [50, expected_second]
    assert expected_second < 50
    assert sum(evaluated_rows[True]) < sum(evaluated_rows[False])
    assert_array_equal(results[True], results[False])


def test_hit_and_run_step_budget_is_checked_before_the_chain_starts() -> None:
    """Check hit and run step budget is checked before the chain starts.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Burn-in 100 and three samples with thinning 10 need 130 steps, one more than 129.

    Regression: An impossible chain-step budget must fail before evaluating the region.
    """
    evaluated_rows: list[int] = []

    def accept_every_row(points: np.ndarray) -> np.ndarray:
        """Accept proposals and record whether initialization evaluates them.

        Parameters
        ----------
        points : numpy.ndarray
            Finite proposal matrix with one design per row.

        Returns
        -------
        numpy.ndarray
            Boolean vector with one true label per proposal.

        Notes
        -----
        The enclosing test expects no call because the chain budget is insufficient.
        """
        evaluated_rows.append(points.shape[0])
        return np.ones(points.shape[0], dtype=bool)

    with pytest.raises(ValueError, match="max_steps=129"):
        point_hit_and_run_sample(
            _UNIT_BOX,
            3,
            rng=np.random.default_rng(5),
            region_criterion=accept_every_row,
            options=HitAndRunOptions(max_steps=129),
        )
    assert evaluated_rows == []


def test_random_backend_dtype_controls_precision_and_advances_generator() -> None:
    """Check random backend dtype controls precision and advances generator.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Single-precision draws are unchanged by a float32 round trip.

    Regression: Single-precision draws must retain precision and advance the generator.
    """
    actual_rng = np.random.default_rng(19)
    actual = random_sample(
        _UNIT_BOX, 8, rng=actual_rng, backend_options=RandomBackendOptions(dtype=np.float32)
    )
    assert actual.dtype == np.float64
    assert actual.shape == (8, 2)
    assert np.all(_UNIT_BOX.classify(actual)[0])
    assert_allclose(actual, actual.astype(np.float32).astype(np.float64), rtol=1e-12, atol=0.0)
    subsequent = random_sample(
        _UNIT_BOX, 8, rng=actual_rng, backend_options=RandomBackendOptions(dtype=np.float32)
    )
    assert not np.allclose(subsequent, actual, rtol=1e-12, atol=1e-12)
    mapped = random_sample(
        _UNIT_BOX, 8, rng=np.random.default_rng(19), backend_options={"dtype": np.float32}
    )
    assert_allclose(mapped, actual, atol=0.0)


def test_latin_hypercube_occupies_each_stratum_once_per_dimension() -> None:
    """Check Latin-hypercube occupies each stratum once per dimension.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Ten samples occupy each of ten equal intervals, called strata, once per dimension.

    Regression: Latin-hypercube sampling must not duplicate or omit a marginal stratum.
    """
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    latin = latin_hypercube_sample(box, 10, rng=np.random.default_rng(321))
    assert np.all(box.classify(latin)[0])
    # Multiplication by ten converts each normalized coordinate to its stratum index.
    normalized = (latin - box.lower) / box.lengths
    for dimension in range(2):
        assert_array_equal(np.sort((normalized[:, dimension] * 10).astype(int)), np.arange(10))


def test_generator_copy_replays_a_latin_hypercube_design_after_earlier_spawns() -> None:
    """Check generator copy replays a Latin-hypercube design after earlier spawns.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A full generator copy gives the parent's next Latin-hypercube design.

    SciPy's Latin-hypercube sampler spawns a child generator from the seed sequence, so the copy
    must carry the spawn count as well as the bit state.

    Regression: Generator copies must retain child-spawn history as well as bit state.
    """
    parent = np.random.default_rng(5)
    latin_hypercube_sample(_UNIT_BOX, 4, rng=parent)
    saved = copy_generator(parent)
    replayed = latin_hypercube_sample(_UNIT_BOX, 4, rng=saved)
    assert_array_equal(replayed, latin_hypercube_sample(_UNIT_BOX, 4, rng=parent))
    assert_array_equal(saved.random(3), parent.random(3))


def test_strength_two_latin_hypercube_covers_each_coarse_cell_once() -> None:
    """Check strength two Latin-hypercube covers each coarse cell once.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Nine strength-two samples use three strata per axis, so they fill the 3 * 3 cells.

    Regression: Strength-two designs must cover each pair of coarse coordinate strata once.
    """
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    orthogonal = latin_hypercube_sample(
        box, 9, rng=np.random.default_rng(322), strength=2, scramble=False
    )
    assert orthogonal.shape == (9, 2)
    assert np.all(box.classify(orthogonal)[0])
    coarse_strata = np.floor(3 * (orthogonal - box.lower) / box.lengths).astype(int)
    assert set(map(tuple, coarse_strata)) == {
        (first, second) for first in range(3) for second in range(3)
    }


def test_latin_hypercube_backend_options_accept_typed_and_named_controls() -> None:
    """Check Latin-hypercube backend options accept typed and named controls.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The same seed and unscrambled maximin controls must give identical rows. Each coordinate must
    still occupy all eight strata.

    Regression: Typed and named backend controls must produce the same stratified design.
    """
    typed = latin_hypercube_sample(
        _UNIT_BOX,
        8,
        rng=np.random.default_rng(29),
        backend_options=LatinHypercubeBackendOptions(scramble=False, criterion="maximin"),
    )
    mapped = latin_hypercube_sample(
        _UNIT_BOX,
        8,
        rng=np.random.default_rng(29),
        backend_options={"Scramble": False, "Criterion": "maximin"},
    )
    assert_allclose(mapped, typed, atol=0.0)
    for dimension in range(2):
        assert_array_equal(np.sort(np.floor(8 * typed[:, dimension]).astype(int)), np.arange(8))


@pytest.mark.parametrize(
    ("sampler", "key"),
    [(random_sample, "Like"), (latin_hypercube_sample, "Smooth")],
)
def test_unsupported_backend_option_names_raise_naming_the_option(
    sampler: Callable[..., np.ndarray], key: str
) -> None:
    """Check unsupported backend option names raise naming the option.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.
    key : str
        Unsupported backend option name supplied by this parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The random and Latin-hypercube backends reject their respective unsupported keys before drawing
    samples.

    Regression: Unsupported backend controls must fail with the offending option name.
    """
    with pytest.raises(ValueError, match=key.casefold()):
        sampler(_UNIT_BOX, 1, rng=np.random.default_rng(1), backend_options={key: 0.0})


def test_latin_hypercube_iterations_preserve_strata_and_maximin_quality() -> None:
    """Check Latin-hypercube iterations preserve strata and maximin quality.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    More candidate designs cannot reduce the best smallest pairwise distance.

    The first candidate of both requests comes from the same generator state.

    Regression: Additional maximin candidates must not reduce the best minimum distance.
    """
    box = Box(np.zeros(3), np.ones(3))
    single = latin_hypercube_sample(
        box,
        12,
        rng=np.random.default_rng(47),
        backend_options={"Criterion": "maximin", "Iterations": 1},
    )
    repeated = latin_hypercube_sample(
        box,
        12,
        rng=np.random.default_rng(47),
        backend_options={"Criterion": "maximin", "Iterations": 8},
    )
    assert np.min(pdist(repeated)) >= np.min(pdist(single))
    for dimension in range(3):
        assert_array_equal(
            np.sort(np.floor(12 * repeated[:, dimension]).astype(int)), np.arange(12)
        )


def test_maximin_ranking_selects_the_best_unscrambled_four_point_design() -> None:
    """Check maximin ranking selects the best unscrambled four point design.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Rank candidates by their smallest pairwise distance.

    An unscrambled four-point design puts coordinates at 1/8, 3/8, 5/8, and 7/8. A diagonal design
    has the smallest distance sqrt(2)/4. The design (1/8, 3/8), (3/8, 7/8), (5/8, 1/8), (7/8, 5/8)
    reaches the largest possible value sqrt(5)/4. More than 60 percent of single candidates reach
    it, so all 16 candidates miss it with a probability below 0.4**16 = 4e-7.

    Regression: Maximin ranking must select the four-point optimum rather than a poorer candidate.
    """
    design = latin_hypercube_sample(
        _UNIT_BOX,
        4,
        rng=np.random.default_rng(5),
        scramble=False,
        criterion="maximin",
        iterations=16,
    )
    assert_allclose(np.min(pdist(design)), np.sqrt(5.0) / 4.0, rtol=1e-12)
    for dimension in range(2):
        assert_allclose(np.sort(design[:, dimension]), [0.125, 0.375, 0.625, 0.875], atol=1e-12)


def test_hit_and_run_is_reproducible_and_feasible() -> None:
    """Check hit and run is reproducible and feasible.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The region is the unit disk inside the unit square. Equal seeds must reproduce the chain while
    its coordinates vary.

    Regression: Seeded hit-and-run must move and keep all returned rows feasible.
    """
    options = HitAndRunOptions(
        burn_in_steps=5,
        thinning_steps=3,
        thinning_criterion="last",
        ball_walk_probability=0.3,
        line_search_first_search="linear",
        line_search_tolerance=1e-8,
        thinning_distance_metric="cityblock",
    )

    def criterion(points: np.ndarray) -> np.ndarray:
        """Classify points by membership in the closed unit disk.

        Parameters
        ----------
        points : numpy.ndarray
            Finite matrix of two-dimensional Cartesian design rows.

        Returns
        -------
        numpy.ndarray
            Boolean vector that is true exactly when each squared radius is at most one.

        Notes
        -----
        The sum of squared Cartesian coordinates is the squared Euclidean radius.
        """
        return np.sum(points**2, axis=1) <= 1.0

    first = point_hit_and_run_sample(
        _UNIT_BOX, 8, rng=np.random.default_rng(8), region_criterion=criterion, options=options
    )
    second = point_hit_and_run_sample(
        _UNIT_BOX, 8, rng=np.random.default_rng(8), region_criterion=criterion, options=options
    )
    assert first.shape == (8, 2)
    assert np.all(_UNIT_BOX.classify(first)[0])
    assert np.ptp(first, axis=0).max() > 1e-3
    assert_allclose(first, second)
    assert np.all(criterion(first))


def test_hit_and_run_samples_a_region_that_reaches_the_box_face() -> None:
    """Check that hit-and-run samples a region whose feasible set touches the box faces.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The region is the part of the box ``[0, 6]^2`` outside the circle of radius 2 about
    ``[3, 3]``. It touches all four box faces, so chain rays end on the faces. Rounding of
    ``origin + step * direction`` can put such a face point a few units in the last place
    outside the unit box. The line search clips each ray point to the box before the
    criterion call, so the sampler maps it to physical coordinates without a domain error.
    Every returned row must lie in the box and outside the circle.

    Regression: rounding of a face point stops the chain with the ``ValueError`` "unit_samples
    must have box width and lie in [0, 1]".
    """
    design_box = Box([0.0, 0.0], [6.0, 6.0])

    def outside_circle(points: np.ndarray) -> np.ndarray:
        """Classify points as outside the circle of radius 2 about ``[3, 3]``.

        Parameters
        ----------
        points : numpy.ndarray
            Finite matrix of two-dimensional design rows.

        Returns
        -------
        numpy.ndarray
            Boolean vector that is true when the Euclidean distance to ``[3, 3]`` is at least 2.
        """
        return np.linalg.norm(points - 3.0, axis=1) >= 2.0

    samples = point_hit_and_run_sample(
        design_box,
        16,
        rng=0,
        region_criterion=outside_circle,
        options=HitAndRunOptions(burn_in_steps=20, thinning_steps=5),
    )
    assert samples.shape == (16, 2)
    assert np.all(design_box.contains(samples))
    assert np.all(outside_circle(samples))


class _RayMidpointGenerator(np.random.Generator):
    """Draw the lower bound as the random candidate and the positive axis as every direction."""

    def random(self, size: int | tuple[int, ...] | None = None, **_: object) -> float | np.ndarray:
        """Return zeros as controlled uniform draws.

        Parameters
        ----------
        size : int | tuple[int, ...] | None
            Requested draw shape; None selects a scalar.
        **_ : object
            Ignored generator options accepted by this controlled replacement.

        Returns
        -------
        float | numpy.ndarray
            Zero scalar for no size; otherwise an array of zeros with the requested shape.

        Notes
        -----
        The deterministic draws place random starting candidates at the lower box bound.
        """
        return 0.0 if size is None else np.zeros(size)

    def integers(
        self, *args: int, size: int | tuple[int, ...] | None = None, **_: object
    ) -> np.ndarray:
        """Return zeros as controlled integer draws.

        Parameters
        ----------
        size : int | tuple[int, ...] | None
            Requested draw shape; None produces a zero-dimensional array.
        *args : int
            Ignored integer bounds from the generator call.
        **_ : object
            Ignored generator options accepted by this controlled replacement.

        Returns
        -------
        numpy.ndarray
            Integer zero array with the requested shape.

        Notes
        -----
        Zero chooses the first coordinate when the sampler selects a direction.
        """
        return np.zeros(size, dtype=int)

    def normal(self, *, size: int | tuple[int, ...], **_: object) -> np.ndarray:
        """Return ones as a controlled normal direction.

        Parameters
        ----------
        size : int | tuple[int, ...]
            Requested direction shape.
        **_ : object
            Ignored generator options accepted by this controlled replacement.

        Returns
        -------
        numpy.ndarray
            Array of ones with the requested shape.

        Notes
        -----
        In the one-dimensional free subspace, this direction follows the positive axis.
        """
        return np.ones(size)


@pytest.mark.parametrize(("grid_points", "found"), [(1, True), (2, False)])
def test_hit_and_run_single_point_line_scan_evaluates_the_ray_midpoint(
    grid_points: int, found: bool
) -> None:
    """Check hit and run single point line scan evaluates the ray midpoint.

    Parameters
    ----------
    grid_points : int
        Number of initial line-scan points: one selects the midpoint; two select endpoints.
    found : bool
        Whether the chosen scan reaches the only feasible point, x=0.5.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Only x = 0.5 is feasible, and the preferred start 0.25 is infeasible.

    The second coordinate is fixed at 2. The controlled generator places the random candidate at x =
    0 and the scan ray along +x, so the ray crosses [0, 1]. The scan ray has no component along the
    fixed coordinate; such a component would end the ray at its start. One scan point lies at the
    ray midpoint 0.5. Two scan points lie at the ray ends 0 and 1 and miss the feasible point.

    Regression: A one-point initialization scan must use the ray midpoint instead of an endpoint.
    """
    options = HitAndRunOptions(
        initial_point=np.array([0.25, 2.0]),
        initial_random_draws=1,
        initial_line_scans=1,
        initial_line_scan_grid_points=grid_points,
        burn_in_steps=2,
        thinning_steps=1,
    )

    def sample() -> np.ndarray:
        """Run the controlled midpoint-initialization sampling case.

        No input arguments.

        Returns
        -------
        numpy.ndarray
            Two design rows with x=0.5 and the fixed second coordinate two, if initialization
            succeeds.

        Notes
        -----
        The captured grid-point count determines whether the scan reaches the only feasible x value.
        Initialization otherwise raises RuntimeError.
        """
        return point_hit_and_run_sample(
            Box([0.0, 2.0], [1.0, 2.0]),
            2,
            rng=_RayMidpointGenerator(np.random.PCG64(1)),
            region_criterion=lambda rows: np.abs(rows[:, 0] - 0.5) < 1e-12,
            options=options,
        )

    if found:
        assert_allclose(sample(), [[0.5, 2.0], [0.5, 2.0]], atol=1e-14)
    else:
        with pytest.raises(RuntimeError, match="initial point"):
            sample()


@pytest.mark.parametrize("count", [0, 1])
def test_hit_and_run_configuration_rejects_mismatched_initial_width(count: int) -> None:
    """Check hit and run configuration rejects mismatched initial width.

    Parameters
    ----------
    count : int
        Parameterized count or count scale used by the stated numerical case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Counts zero and one use a two-dimensional box with a one-coordinate start. A mapping is not a
    HitAndRunOptions instance.

    Regression: Empty requests must not bypass initial-point width and options-type validation.
    """
    with pytest.raises(ValueError, match="initial_point"):
        point_hit_and_run_sample(
            _UNIT_BOX,
            count,
            rng=np.random.default_rng(1),
            options=HitAndRunOptions(initial_point=[0.5]),
        )
    with pytest.raises(TypeError, match="options"):
        point_hit_and_run_sample(Box([0], [1]), count, rng=np.random.default_rng(1), options={})


def test_hit_and_run_options_own_nested_arrays_and_roundtrip_value_equality() -> None:
    """Check hit and run options own nested arrays and roundtrip value equality.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The point and variance arrays are owned snapshots. A pickle round trip must preserve equality
    and read-only flags.

    Regression: Caller edits and serialization must not change immutable hit-and-run options.
    """
    point = np.array([0.25, 0.75])
    variance = np.array([1.0, 2.0])
    options = HitAndRunOptions(initial_point=point, thinning_distance_options={"V": variance})
    point[:] = 99
    variance[:] = 99
    assert_allclose(options.initial_point, [0.25, 0.75], atol=1e-12)
    assert_allclose(options.thinning_distance_options["V"], [1, 2], atol=1e-12)
    restored = pickle.loads(pickle.dumps(options))
    assert restored == options
    assert not restored.initial_point.flags.writeable
    assert not restored.thinning_distance_options["V"].flags.writeable


@pytest.mark.parametrize(
    ("option", "token"),
    [
        (
            {"ball_walk_minimum_radius_factor": 0.2, "ball_walk_initial_radius_factor": 0.1},
            "radius factors",
        ),
        (
            {"ball_walk_minimum_acceptance_ratio": 0.8, "ball_walk_maximum_acceptance_ratio": 0.2},
            "minimum acceptance ratio",
        ),
        ({"ball_walk_target_acceptance_ratio": 0.0}, "acceptance ratios"),
        ({"ball_walk_ensure_in_box": 1}, "ball_walk_ensure_in_box"),
        ({"burn_in_steps": False}, "burn_in_steps"),
    ],
)
def test_hit_and_run_option_ordering_and_types_are_validated(
    option: dict[str, float | int | bool], token: str
) -> None:
    """Check hit and run option ordering and types are validated.

    Parameters
    ----------
    option : dict[str, float | int | bool]
        Invalid hit-and-run option mapping for the selected ordering or type case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Cases reverse radius or acceptance bounds, set a zero target ratio, or supply integers and
    Booleans for distinct option domains.

    Regression: Inconsistent adaptation ranges and non-Boolean controls must fail at construction.
    """
    with pytest.raises(ValueError, match=token):
        HitAndRunOptions(**option)  # type: ignore[arg-type]


@pytest.mark.parametrize("sampler", _STOCHASTIC_SAMPLERS)
def test_empty_sampling_uses_neither_the_generator_nor_the_predicate(
    sampler: Callable[..., np.ndarray],
) -> None:
    """Check empty sampling uses neither the generator nor the predicate.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Empty output has two columns. Subsequent generator values must match an untouched generator with
    the same seed.

    Regression: Zero-count sampling must not draw random values or evaluate the region.
    """
    actual_rng = np.random.default_rng(17)
    expected_rng = np.random.default_rng(17)
    sample = sampler(
        _UNIT_BOX,
        0,
        rng=actual_rng,
        region_criterion=lambda _: pytest.fail("empty sampling called the predicate"),
    )
    assert sample.shape == (0, 2)
    assert_allclose(actual_rng.random(5), expected_rng.random(5), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sampler", _STOCHASTIC_SAMPLERS)
def test_samplers_reject_dimensionless_boxes_and_boolean_counts(
    sampler: Callable[..., np.ndarray],
) -> None:
    """Check samplers reject dimensionless boxes and boolean counts.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.

    Returns
    -------
    None
        No value.

    Notes
    -----
    These samplers require at least one design variable and an integer count that is not Boolean.

    Regression: Stochastic samplers must not accept dimensionless boxes or Boolean sample counts.
    """
    with pytest.raises(ValueError, match="design variable"):
        sampler(Box(np.empty(0), np.empty(0)), 1, rng=np.random.default_rng(1))
    with pytest.raises(TypeError, match="integer"):
        sampler(Box(np.zeros(1), np.ones(1)), True, rng=np.random.default_rng(1))


def test_full_factorial_rejects_dimensionless_boxes_and_boolean_counts() -> None:
    """Check full factorial rejects dimensionless boxes and boolean counts.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A Cartesian grid requires at least one design variable and a non-Boolean integer count.

    Regression: Factorial sampling must not accept dimensionless boxes or Boolean sample counts.
    """
    with pytest.raises(ValueError, match="design variable"):
        full_factorial_sample(Box(np.empty(0), np.empty(0)), 1)
    with pytest.raises(TypeError, match="integer"):
        full_factorial_sample(Box(np.zeros(1), np.ones(1)), True)


@pytest.mark.parametrize("sampler", _STOCHASTIC_SAMPLERS)
@pytest.mark.parametrize(
    "callback",
    [lambda sample: np.ones(sample.shape[0]), lambda _sample: np.array([True, False])],
    ids=["numeric-mask", "wrong-length"],
)
def test_sampling_callbacks_validate_boolean_cardinality(
    sampler: Callable[..., np.ndarray], callback: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Check sampling callbacks validate boolean cardinality.

    Parameters
    ----------
    sampler : Callable[..., numpy.ndarray]
        Parameterized sampling function exercised by this behavior check.
    callback : Callable[[numpy.ndarray], numpy.ndarray]
        Controlled region callback that violates label type or cardinality.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A valid predicate returns one Boolean per requested row. Both controlled callbacks violate this
    contract.

    Regression: Region callbacks must not accept numeric masks or the wrong number of labels.
    """
    options = (
        {
            "options": HitAndRunOptions(
                initial_random_draws=1,
                initial_line_scans=1,
                initial_line_scan_grid_points=1,
                burn_in_steps=0,
                thinning_steps=1,
            )
        }
        if sampler is point_hit_and_run_sample
        else {}
    )
    with pytest.raises(ValueError, match="boolean"):
        sampler(
            Box(np.zeros(1), np.ones(1)),
            1,
            rng=np.random.default_rng(2),
            region_criterion=callback,
            **options,
        )
