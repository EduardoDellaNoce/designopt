# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Halton and Sobol sequence order, balance and continuation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import qmc

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.sampling import halton_sample, sobol_sample

_UNIT_BOX = Box(np.zeros(3), np.ones(3))


def test_halton_reverses_digits_in_successive_prime_bases() -> None:
    """The first carry in bases two, three and five must move to the next fractional digit."""
    assert_allclose(
        halton_sample(_UNIT_BOX, 6),
        [
            [0.0, 0.0, 0.0],
            [1 / 2, 1 / 3, 1 / 5],
            [1 / 4, 2 / 3, 2 / 5],
            [3 / 4, 1 / 9, 3 / 5],
            [1 / 8, 4 / 9, 4 / 5],
            [5 / 8, 7 / 9, 1 / 25],
        ],
        rtol=2e-15,
    )


def test_sobol_uses_joe_kuo_gray_code_order() -> None:
    """Reproduce the Joe-Kuo example at https://web.maths.unsw.edu.au/~fkuo/sobol/."""
    assert_array_equal(
        sobol_sample(_UNIT_BOX, 10),
        [
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0.75, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.375, 0.375, 0.625],
            [0.875, 0.875, 0.125],
            [0.625, 0.125, 0.875],
            [0.125, 0.625, 0.375],
            [0.1875, 0.3125, 0.9375],
            [0.6875, 0.8125, 0.4375],
        ],
    )


@pytest.mark.parametrize("sampler", [halton_sample, sobol_sample])
def test_sequence_covers_the_box_more_evenly_than_a_fixed_random_draw(
    sampler: Callable[..., FloatArray],
) -> None:
    """Correlated coordinate columns can destroy coverage despite balanced marginals."""
    uniform = np.random.default_rng(59).random((256, 3))
    assert qmc.discrepancy(sampler(_UNIT_BOX, 256)) < qmc.discrepancy(uniform)


@pytest.mark.parametrize(
    ("sampler", "block_sizes"),
    [(halton_sample, (16, 27, 25)), (sobol_sample, (32, 32, 32))],
)
def test_scrambled_blocks_retain_one_point_in_each_coordinate_interval(
    sampler: Callable[..., FloatArray], block_sizes: tuple[int, ...]
) -> None:
    """Independent randomization of individual rows would break digit balance."""
    for column, size in enumerate(block_sizes):
        points = sampler(_UNIT_BOX, size, start_index=size, scramble=True, rng=81)
        assert_array_equal(np.sort(np.floor(size * points[:, column])), np.arange(size))


@pytest.mark.parametrize("sampler", [halton_sample, sobol_sample])
def test_seeded_blocks_extend_the_same_sequence_across_fixed_coordinates(
    sampler: Callable[..., FloatArray],
) -> None:
    """Changing the block length or adding a fixed coordinate must not change the free rows."""
    box = Box(np.array([0.0, 3.0, 0.0, 0.0]), np.array([1.0, 3.0, 1.0, 1.0]))
    first = sampler(box, 7, scramble=True, rng=9)
    rest = sampler(box, 10, start_index=7, scramble=True, rng=9)
    whole = sampler(_UNIT_BOX, 17, scramble=True, rng=9)
    assert_array_equal(np.vstack([first, rest]), np.insert(whole, 1, 3, axis=1))
    assert not np.array_equal(whole, sampler(_UNIT_BOX, 17, scramble=True, rng=10))


@pytest.mark.parametrize("sampler", [halton_sample, sobol_sample])
def test_sequence_validates_empty_blocks_and_stops_before_index_wraparound(
    sampler: Callable[..., FloatArray],
) -> None:
    """An out-of-range index must not silently restart the sequence."""
    assert sampler(_UNIT_BOX, 0).shape == (0, 3)
    with pytest.raises(TypeError, match="scramble"):
        sampler(_UNIT_BOX, 0, scramble=1)
    with pytest.raises(ValueError, match="start_index"):
        sampler(_UNIT_BOX, 2, start_index=2**53 - 1)
    assert sampler(_UNIT_BOX, 1, start_index=2**53 - 1)[0, 0] > 0


def test_sobol_limits_only_the_free_coordinates() -> None:
    """A missing direction must fail before any Sobol rows are generated."""
    box = Box(np.zeros(21202), np.ones(21202))
    with pytest.raises(ValueError, match="21201"):
        sobol_sample(box, 0)
