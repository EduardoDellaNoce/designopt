# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the comparison of the individual and the all-feasible product sampler."""

from __future__ import annotations

import math

import numpy as np
import pytest

from examples.simple_examples.product_sampling_comparison import compare_product_samplers


def test_both_samplers_return_members_of_the_product() -> None:
    """Both samplers return only product members and count proposals and membership tests apart."""
    comparison = compare_product_samplers(number_samples=50, rng=3)
    for result in (comparison.individual, comparison.all_feasible):
        assert result.samples.shape == (50, 4)
        for region, columns in zip(comparison.regions, comparison.layout.indices, strict=True):
            assert np.all(region.classify(result.samples[:, columns]).is_inside)
    # The joint sampler tests each complete-design proposal with each of the three components.
    # The individual sampler tests each component row with its own component only.
    assert comparison.all_feasible_membership_tests == 3 * comparison.all_feasible_proposals
    assert comparison.individual_membership_tests == comparison.individual_proposals
    np.testing.assert_array_equal(comparison.acceptance_probabilities, (math.pi / 4.0, 0.4, 0.5))


def test_product_sampling_rejects_too_few_samples() -> None:
    """A request for fewer than four complete designs raises."""
    with pytest.raises(ValueError, match="number_samples"):
        compare_product_samplers(number_samples=3)
