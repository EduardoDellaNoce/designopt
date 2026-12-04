# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check full-factorial, random, Latin-hypercube, and hit-and-run sampling."""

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
    """Full-factorial sampling varies the first coordinate fastest."""
    sample = full_factorial_sample(_UNIT_BOX, 4)
    assert_allclose(sample, [[0, 0], [1, 0], [0, 1], [1, 1]])


def test_full_factorial_condensed_levels_avoid_boundaries() -> None:
    """Condensed full-factorial levels stay off the box boundaries."""
    box = Box(np.array([-1.0, 10.0]), np.array([1.0, 20.0]))
    # Two condensed levels lie at one third and two thirds of each side.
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
    """Equal seeds reproduce a random sample of the requested shape inside the box."""
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    first = random_sample(box, 10, rng=np.random.default_rng(123))
    second = random_sample(box, 10, rng=np.random.default_rng(123))
    assert first.shape == (10, 2)
    assert np.all(box.classify(first)[0])
    assert_allclose(first, second)


def test_random_rejection_keeps_only_region_points() -> None:
    """Random rejection sampling returns only points inside the region."""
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
    """The proposal limit caps region criterion rows exactly, with no oversized final batch."""
    evaluated_rows: list[int] = []

    def reject_every_row(points: np.ndarray) -> np.ndarray:
        """Reject every proposal and record the batch size."""
        evaluated_rows.append(points.shape[0])
        return np.zeros(points.shape[0], dtype=bool)

    # The limit 7 allows one batch of 4 rows and one of 3; every row is rejected.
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
    """``adaptive_batch_size`` sizes later batches by the remaining need and keeps the rows."""
    evaluated_rows: dict[bool, list[int]] = {False: [], True: []}
    results: dict[bool, np.ndarray] = {}
    for adaptive in (False, True):

        def accept_most_rows(points: np.ndarray, adaptive: bool = adaptive) -> np.ndarray:
            """Accept rows with a first coordinate of at most 0.9 and record the batch size."""
            evaluated_rows[adaptive].append(points.shape[0])
            return points[:, 0] <= 0.9

        results[adaptive] = random_sample(
            _UNIT_BOX,
            50,
            rng=np.random.default_rng(8),
            region_criterion=accept_most_rows,
            adaptive_batch_size=adaptive,
        )
    # Both calls draw the same first batch of 50 rows, so its accepted count is known.
    # The second adaptive batch holds ceil((50 - a) * 50 / a) rows for a accepted rows.
    first_accepted = int(np.count_nonzero(np.random.default_rng(8).random((50, 2))[:, 0] <= 0.9))
    expected_second = -(-(50 - first_accepted) * 50 // first_accepted)
    assert evaluated_rows[False] == [50, 50]
    assert evaluated_rows[True][:2] == [50, expected_second]
    assert expected_second < 50
    assert sum(evaluated_rows[True]) < sum(evaluated_rows[False])
    # Both calls return the first 50 accepted rows of one draw sequence.
    assert_array_equal(results[True], results[False])


def test_hit_and_run_step_budget_is_checked_before_the_chain_starts() -> None:
    """An impossible hit-and-run step budget raises before the region is evaluated."""
    evaluated_rows: list[int] = []

    def accept_every_row(points: np.ndarray) -> np.ndarray:
        """Accept every proposal and record the batch size."""
        evaluated_rows.append(points.shape[0])
        return np.ones(points.shape[0], dtype=bool)

    # Burn-in 100 and three samples with thinning 10 need 130 steps, one more than 129.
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
    """A float32 random backend keeps single-precision draws and advances the generator."""
    actual_rng = np.random.default_rng(19)
    actual = random_sample(
        _UNIT_BOX, 8, rng=actual_rng, backend_options=RandomBackendOptions(dtype=np.float32)
    )
    assert actual.dtype == np.float64
    assert actual.shape == (8, 2)
    assert np.all(_UNIT_BOX.classify(actual)[0])
    # Single-precision draws are unchanged by a float32 round trip.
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
    """A Latin-hypercube sample occupies each stratum once per dimension."""
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    latin = latin_hypercube_sample(box, 10, rng=np.random.default_rng(321))
    assert np.all(box.classify(latin)[0])
    # Multiplication by ten converts each normalized coordinate to its stratum index.
    normalized = (latin - box.lower) / box.lengths
    for dimension in range(2):
        assert_array_equal(np.sort((normalized[:, dimension] * 10).astype(int)), np.arange(10))


def test_generator_copy_replays_a_latin_hypercube_design_after_earlier_spawns() -> None:
    """A generator copy keeps the spawn count and replays the next Latin-hypercube design."""
    parent = np.random.default_rng(5)
    latin_hypercube_sample(_UNIT_BOX, 4, rng=parent)
    saved = copy_generator(parent)
    replayed = latin_hypercube_sample(_UNIT_BOX, 4, rng=saved)
    # SciPy spawns a child generator, so the copy must carry the spawn count and the bit state.
    assert_array_equal(replayed, latin_hypercube_sample(_UNIT_BOX, 4, rng=parent))
    assert_array_equal(saved.random(3), parent.random(3))


def test_strength_two_latin_hypercube_covers_each_coarse_cell_once() -> None:
    """A strength-two Latin hypercube covers each pair of coarse strata once."""
    box = Box(np.array([-1.0, 2.0]), np.array([1.0, 4.0]))
    orthogonal = latin_hypercube_sample(
        box, 9, rng=np.random.default_rng(322), strength=2, scramble=False
    )
    assert orthogonal.shape == (9, 2)
    assert np.all(box.classify(orthogonal)[0])
    # Nine strength-two samples use three strata per axis and fill the 3 * 3 cells.
    coarse_strata = np.floor(3 * (orthogonal - box.lower) / box.lengths).astype(int)
    assert set(map(tuple, coarse_strata)) == {
        (first, second) for first in range(3) for second in range(3)
    }


def test_latin_hypercube_backend_options_accept_typed_and_named_controls() -> None:
    """Typed and named Latin-hypercube backend options give the same stratified design."""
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
    """An unsupported backend option raises an error that names the option."""
    with pytest.raises(ValueError, match=key.casefold()):
        sampler(_UNIT_BOX, 1, rng=np.random.default_rng(1), backend_options={key: 0.0})


def test_latin_hypercube_iterations_preserve_strata_and_maximin_quality() -> None:
    """More maximin iterations keep the strata and do not reduce the minimum distance."""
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
    # Both requests draw their first candidate from the same generator state.
    assert np.min(pdist(repeated)) >= np.min(pdist(single))
    for dimension in range(3):
        assert_array_equal(
            np.sort(np.floor(12 * repeated[:, dimension]).astype(int)), np.arange(12)
        )


def test_maximin_ranking_selects_the_best_unscrambled_four_point_design() -> None:
    """Maximin ranking selects the optimal unscrambled four-point design."""
    design = latin_hypercube_sample(
        _UNIT_BOX,
        4,
        rng=np.random.default_rng(5),
        scramble=False,
        criterion="maximin",
        iterations=16,
    )
    # Unscrambled coordinates are 1/8, 3/8, 5/8, and 7/8; a diagonal design has distance sqrt(2)/4.
    # The best design reaches sqrt(5)/4. Over 60 percent of candidates reach it,
    # so all 16 miss it with a probability below 0.4**16 = 4e-7.
    assert_allclose(np.min(pdist(design)), np.sqrt(5.0) / 4.0, rtol=1e-12)
    for dimension in range(2):
        assert_allclose(np.sort(design[:, dimension]), [0.125, 0.375, 0.625, 0.875], atol=1e-12)


def test_hit_and_run_is_reproducible_and_feasible() -> None:
    """Seeded hit-and-run is reproducible, moves, and returns only feasible rows."""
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
        """Return True inside the closed unit disk."""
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
    """Hit-and-run samples a region that touches the box faces without a domain error."""
    # The region touches all four box faces, so chain rays end on the faces. Rounding can put
    # a face point just outside the unit box; the line search must clip it before the criterion.
    design_box = Box([0.0, 0.0], [6.0, 6.0])

    def outside_circle(points: np.ndarray) -> np.ndarray:
        """Return True outside the circle of radius 2 about ``[3, 3]``."""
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
        """Return zeros, which put random candidates at the lower box bound."""
        return 0.0 if size is None else np.zeros(size)

    def integers(
        self, *args: int, size: int | tuple[int, ...] | None = None, **_: object
    ) -> np.ndarray:
        """Return zeros, which select the first coordinate as the direction."""
        return np.zeros(size, dtype=int)

    def normal(self, *, size: int | tuple[int, ...], **_: object) -> np.ndarray:
        """Return ones, which point along the positive axis of the free coordinate."""
        return np.ones(size)


@pytest.mark.parametrize(("grid_points", "found"), [(1, True), (2, False)])
def test_hit_and_run_single_point_line_scan_evaluates_the_ray_midpoint(
    grid_points: int, found: bool
) -> None:
    """A one-point initial line scan evaluates the ray midpoint instead of an endpoint."""
    options = HitAndRunOptions(
        initial_point=np.array([0.25, 2.0]),
        initial_random_draws=1,
        initial_line_scans=1,
        initial_line_scan_grid_points=grid_points,
        burn_in_steps=2,
        thinning_steps=1,
    )

    def sample() -> np.ndarray:
        """Run the controlled midpoint-initialization case."""
        return point_hit_and_run_sample(
            Box([0.0, 2.0], [1.0, 2.0]),
            2,
            rng=_RayMidpointGenerator(np.random.PCG64(1)),
            region_criterion=lambda rows: np.abs(rows[:, 0] - 0.5) < 1e-12,
            options=options,
        )

    # Only x = 0.5 is feasible; the preferred start 0.25 is not. The second coordinate is fixed.
    # The controlled generator starts the scan ray at x = 0 along +x. One scan point lies at the
    # midpoint 0.5; two scan points lie at the ray ends 0 and 1 and miss it.
    if found:
        assert_allclose(sample(), [[0.5, 2.0], [0.5, 2.0]], atol=1e-14)
    else:
        with pytest.raises(RuntimeError, match="initial point"):
            sample()


@pytest.mark.parametrize("count", [0, 1])
def test_hit_and_run_configuration_rejects_mismatched_initial_width(count: int) -> None:
    """Empty requests still check the initial-point width and the options type."""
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
    """Hit-and-run options own read-only copies of their arrays and survive pickling."""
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
    """Inconsistent adaptation ranges and non-Boolean controls fail at construction."""
    with pytest.raises(ValueError, match=token):
        HitAndRunOptions(**option)  # type: ignore[arg-type]


@pytest.mark.parametrize("sampler", _STOCHASTIC_SAMPLERS)
def test_empty_sampling_uses_neither_the_generator_nor_the_predicate(
    sampler: Callable[..., np.ndarray],
) -> None:
    """Zero-count sampling neither draws random values nor evaluates the region."""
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
    """Stochastic samplers reject dimensionless boxes and Boolean sample counts."""
    with pytest.raises(ValueError, match="design variable"):
        sampler(Box(np.empty(0), np.empty(0)), 1, rng=np.random.default_rng(1))
    with pytest.raises(TypeError, match="integer"):
        sampler(Box(np.zeros(1), np.ones(1)), True, rng=np.random.default_rng(1))


def test_full_factorial_rejects_dimensionless_boxes_and_boolean_counts() -> None:
    """Full-factorial sampling rejects dimensionless boxes and Boolean sample counts."""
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
    """Region callbacks must return one Boolean per row; numeric or short masks raise."""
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
