# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the independent purity estimate of a solution space and its Wilson score interval."""

from __future__ import annotations

from typing import Never

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoundingBoxRegion,
    ComponentLayout,
    PlanarCut,
    PlanarRegion,
    estimate_solution_space_purity,
)

_Z = 1.959963984540054


def _all_accepted(samples: FloatArray) -> DesignEvaluation:
    """Return the satisfied deficit ``-1`` for every design."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def test_box_estimate_keeps_in_region_draws_and_reports_the_wilson_interval() -> None:
    """Box purity keeps only in-region draws and reports the Wilson interval."""
    region = Box([0.2], [0.8])
    estimate = estimate_solution_space_purity(_all_accepted, region, Box([0.0], [1.0]), 200, rng=0)
    assert estimate is not None
    count = estimate.in_region_count
    assert estimate.draw_count == 200
    assert 0 < count < 200
    assert estimate.design_samples.shape == (count, 1)
    assert np.all(region.classify(estimate.design_samples)[0])
    assert estimate.accepted_count == count
    assert estimate.empirical_purity == 1.0
    # At purity one the Wilson lower bound n / (n + z**2) stays below one for finite n, unlike
    # the normal approximation.
    assert estimate.purity_interval == pytest.approx((count / (count + _Z**2), 1.0), abs=1e-12)


def test_unavailable_deficits_reject_and_inactive_limits_accept() -> None:
    """A deficit of positive infinity rejects its design; negative infinity accepts it."""

    def half_unavailable(samples: FloatArray) -> DesignEvaluation:
        """Return ``-inf`` below 0.5 and ``+inf`` above it in the first coordinate."""
        # Positive infinity is the Python signal of an unavailable response, because the
        # ``DesignEvaluation`` contract rejects NaN deficits.
        performance = np.where(samples[:, :1] < 0.5, -np.inf, np.inf)
        return DesignEvaluation(performance, np.empty((len(samples), 0)))

    domain = Box([0.0], [1.0])
    estimate = estimate_solution_space_purity(half_unavailable, domain, domain, 100, rng=1)
    assert estimate is not None
    np.testing.assert_array_equal(estimate.labels, estimate.design_samples[:, 0] < 0.5)
    assert estimate.empirical_purity == pytest.approx(estimate.accepted_count / 100, abs=1e-15)
    lower, upper = estimate.purity_interval  # type: ignore[misc]
    assert 0.0 <= lower <= estimate.empirical_purity <= upper <= 1.0


def test_component_estimate_draws_every_design_inside_the_region() -> None:
    """Component purity draws every design inside the region, sampled per component."""

    def left_half(samples: FloatArray) -> DesignEvaluation:
        """Accept a design when its first coordinate is at most 0.5."""
        return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    # The triangle x + y <= 1 has area 1/2 and the interval z <= 0.25 has length 1/4, so joint
    # unit-box draws would keep only about one eighth. The model accepts x <= 0.5, which holds
    # on the area 3/8 of the triangle, so the true purity is 0.75.
    square = Box([0.0, 0.0], [1.0, 1.0])
    triangle = PlanarRegion(square, (PlanarCut([1.0, 0.0], [-1.0, -1.0], [1.0, 1.0]),))
    interval = BoundingBoxRegion(Box([0.0], [1.0]), Box([0.0], [0.25]))
    layout = ComponentLayout(([0, 1], [2]), 3)
    sampling_box = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    estimate = estimate_solution_space_purity(
        left_half, (triangle, interval), sampling_box, 2000, component_layout=layout, rng=2
    )
    assert estimate is not None
    assert estimate.in_region_count == estimate.draw_count == 2000
    assert estimate.proposal_count >= 2 * 2000
    designs = estimate.design_samples
    assert np.all(triangle.classify(designs[:, :2]).is_inside)
    assert np.all(designs[:, 2] <= 0.25)
    assert estimate.purity_interval is not None
    lower, upper = estimate.purity_interval
    assert lower <= 0.75 <= upper
    with pytest.raises(ValueError, match="component_layout"):
        estimate_solution_space_purity(left_half, (triangle, interval), sampling_box, 4)


def test_no_draw_and_no_in_region_draw_report_unavailable_purity() -> None:
    """No draw, or no in-region draw, reports unavailable purity without model work."""

    def forbidden(samples: FloatArray) -> Never:
        """Fail if the estimator evaluates a design outside the region."""
        raise AssertionError("no draw lies inside the region")

    sampling_box = Box([0.0], [1.0])
    assert estimate_solution_space_purity(forbidden, sampling_box, sampling_box, 0) is None
    estimate = estimate_solution_space_purity(forbidden, Box([2.0], [3.0]), sampling_box, 10, rng=3)
    assert estimate is not None
    assert estimate.in_region_count == 0
    assert estimate.empirical_purity is None
    assert estimate.purity_interval is None


def test_adaptive_component_batches_fill_the_region_with_fewer_proposals() -> None:
    """Adaptive component batches fill every region with fewer membership tests."""
    # The region x + y >= 0.2 covers about 98 percent of its unit sampling box. The first batch
    # misses a few designs, so the default draws two full batches of 1,000 per component; the
    # adaptive mode sizes the second batch from the observed acceptance fraction.
    region = PlanarRegion(Box([0, 0], [1, 1]), cuts=(PlanarCut([0.2, 0], [1, 1], [1, 1]),))
    layout = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)
    results = {
        adaptive: estimate_solution_space_purity(
            _all_accepted,
            [region, region],
            Box(np.zeros(4), np.ones(4)),
            1_000,
            component_layout=layout,
            rng=3,
            need_sized_proposals=adaptive,
        )
        for adaptive in (False, True)
    }
    for result in results.values():
        assert result is not None
        assert result.design_samples.shape == (1_000, 4)
        for columns in ((0, 1), (2, 3)):
            assert np.all(region.classify(result.design_samples[:, columns]).is_inside)
    default, adaptive = results[False], results[True]
    assert default is not None and adaptive is not None
    assert default.proposal_count == 4_000
    assert adaptive.proposal_count < 2_500
