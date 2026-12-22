# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check reference geometry and exclusive hypervolume for minimized objectives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.point import (
    achievement_scalarizing_function,
    hypervolume_contributions,
    ideal_point,
    nadir_estimate,
    normalize_by_intercepts,
    reference_directions,
)


def test_reference_directions_include_each_layer_once() -> None:
    """A second lattice adds interior directions and skips overlaps with the outer lattice."""
    directions = reference_directions(3, 2, inner_partitions=1)
    assert_array_equal(
        directions[:6] * 2,
        [[0, 0, 2], [0, 1, 1], [0, 2, 0], [1, 0, 1], [1, 1, 0], [2, 0, 0]],
    )
    assert_allclose(directions[6:] * 6, [[1, 1, 4], [1, 4, 1], [4, 1, 1]])
    assert_array_equal(reference_directions(2, 4, inner_partitions=1), reference_directions(2, 4))


def test_achievement_scores_use_signed_deviations() -> None:
    """Beating a target improves the augmented score even when another objective ties."""
    front = [[4, 6], [4, 2], [0, 1]]
    scores = achievement_scalarizing_function(front, [2, 4], [1, 2], augmentation=0.5)
    assert_array_equal(scores, [3.5, 2.5, -3.25])


def test_intercepts_differ_from_nadir_and_population_maxima() -> None:
    """The three extreme rows lie on a translated plane with equal intercepts of four."""
    shifted = np.array([[3, 1, 0], [0, 3, 1], [1, 0, 3], [8, 8, 8]])
    values = shifted + np.array([-5, 20, 1])
    assert_array_equal(ideal_point(values), [-5, 20, 1])
    assert_array_equal(nadir_estimate(values), [-2, 23, 4])
    assert_allclose(normalize_by_intercepts(values), shifted / 4)


def test_singular_extremes_fall_back_to_front_then_population() -> None:
    """Constant front columns use the population span and constant population columns stay zero."""
    values = [[0, 2, 1], [1, 0, 1], [2, 4, 6]]
    expected = [[0, 1, 0], [1, 0, 0], [2, 2, 1]]
    assert_array_equal(normalize_by_intercepts(values), expected)
    assert_array_equal(normalize_by_intercepts([[3, 1]]), [[0, 0]])


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_exclusive_strips(dimension: int) -> None:
    """Each unit vector owns a strip with length two and unit widths in all other axes."""
    front = np.eye(dimension)
    assert_array_equal(hypervolume_contributions(front, np.full(dimension, 3)), [2] * dimension)


def test_dominated_boxes_still_reduce_exclusive_area() -> None:
    """A dominated box limits the first contribution and duplicate rows contribute zero."""
    front = [[0, 0], [1, 1], [-1, 3], [3, -1], [-1, 3], [4, 0]]
    assert_array_equal(hypervolume_contributions(front, [4, 4]), [5, 0, 0, 1, 0, 0])


def test_tiny_contributions_do_not_disappear_in_subtraction() -> None:
    """A narrow strip survives even when both total volumes round to the same value."""
    front = [[0, 0, 0, 0], [1e-20, 0, 0, 0]]
    assert_array_equal(hypervolume_contributions(front, [1] * 4), [1e-20, 0])
    assert hypervolume_contributions([[0, 0]], [1e-200, 1e-200]) is None


def test_monte_carlo_counts_only_exclusive_hits() -> None:
    """A fixed seed reproduces an estimate near the four known strip volumes."""
    front = np.eye(4)
    first = hypervolume_contributions(front, [3] * 4, monte_carlo_samples=100_000, rng=3)
    second = hypervolume_contributions(front, [3] * 4, monte_carlo_samples=100_000, rng=3)
    assert_array_equal(first, second)
    assert_allclose(first, [2] * 4, atol=0.2)


def test_empty_matrix_preserves_known_output_shapes() -> None:
    """Empty scores, normalized rows and contributions retain their output dimensions."""
    empty = np.empty((0, 2))
    assert_array_equal(normalize_by_intercepts(empty), empty)
    assert_array_equal(achievement_scalarizing_function(empty, [0, 0], [1, 1]), [])
    assert_array_equal(hypervolume_contributions(empty, [1, 1]), [])
    with pytest.raises(ValueError, match="objectives"):
        nadir_estimate(empty)


def test_invalid_controls_name_the_parameter() -> None:
    """Invalid scales, partition counts, samples and unused seeds fail explicitly."""
    with pytest.raises(ValueError, match="weights"):
        achievement_scalarizing_function([[0, 0]], [1, 1], [0, 1])
    with pytest.raises(ValueError, match="inner_partitions"):
        reference_directions(2, 1, inner_partitions=0)
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        hypervolume_contributions([[0, 0]], [1, 1], monte_carlo_samples=0)
    with pytest.raises(ValueError, match="rng"):
        hypervolume_contributions([[0, 0]], [1, 1], rng=1)
