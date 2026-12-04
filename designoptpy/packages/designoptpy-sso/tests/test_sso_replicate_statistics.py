# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test replicate statistics of batch studies: means, variances, and standard errors.

The cases match the reference vector file ``G205-replicate-statistics.json``.
"""

from __future__ import annotations

import math

import pytest
from numpy.testing import assert_allclose

from designoptpy.sso import descriptive_statistics, paired_difference_statistics


def test_descriptive_statistics_match_hand_computed_moments() -> None:
    """Descriptive statistics match hand-computed moments, also at a large offset."""
    # The squared deviations from 2.5 sum to 5, and the divisor ``n - 1 = 3`` gives 5/3.
    statistics = descriptive_statistics([1.0, 2.0, 3.0, 4.0])
    assert (statistics.count, statistics.missing) == (4, 0)
    assert (statistics.minimum, statistics.maximum) == (1.0, 4.0)
    assert statistics.mean is not None
    assert statistics.sample_variance is not None
    assert statistics.standard_error is not None
    assert_allclose(statistics.mean, 2.5, rtol=1e-12)
    assert_allclose(statistics.sample_variance, 5.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.standard_error, 0.6454972243679028, rtol=1e-12)  # sqrt(5/3) / 2
    # The deviations -1, 0, and 1 give exactly 1.0 when the recurrence centers at the first value.
    offset = descriptive_statistics([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
    assert offset.sample_variance == 1.0


def test_unavailable_observations_are_counted_not_averaged() -> None:
    """``None`` counts as missing, and fewer than two observations give no variance."""
    # One available value cannot estimate a variation.
    one = descriptive_statistics([None, 5.0])
    assert (one.count, one.missing, one.mean) == (1, 1, 5.0)
    assert one.sample_variance is None and one.standard_error is None
    assert (one.minimum, one.maximum) == (5.0, 5.0)
    empty = descriptive_statistics([])
    assert (empty.count, empty.missing) == (0, 0)
    assert all(
        value is None
        for value in (
            empty.mean,
            empty.sample_variance,
            empty.standard_error,
            empty.minimum,
            empty.maximum,
        )
    )


@pytest.mark.parametrize(
    ("values", "error", "message"),
    # NaN in an outcome is a defect, not a missing run. DesignOptRs shares these messages.
    [
        ([1.0, math.nan], ValueError, "statistical observations must be finite or unavailable"),
        ([math.inf], ValueError, "statistical observations must be finite or unavailable"),
        # A Boolean is a truth value, not a measured outcome, although Python treats it as an int.
        ([1.0, True], TypeError, "statistical observations must be real numbers or None"),
    ],
)
def test_nonfinite_or_boolean_observations_are_rejected(
    values: list[float | None], error: type[Exception], message: str
) -> None:
    """NaN and infinity raise ``ValueError``, and a Boolean raises ``TypeError``."""
    with pytest.raises(error, match=f"^{message}$"):
        descriptive_statistics(values)


def test_paired_differences_skip_incomplete_pairs() -> None:
    """Paired differences skip incomplete pairs and give ``case - reference``."""
    # The differences are 2, 3, unavailable, and 0: mean 5/3, sample variance 7/3, and standard
    # error sqrt(7/9). The recurrence ends one unit in the last place low, so the moments use
    # a relative tolerance; counts and extremes are exact.
    statistics = paired_difference_statistics([(3.0, 1.0), (5.0, 2.0), (None, 4.0), (7.0, 7.0)])
    assert (statistics.count, statistics.missing) == (3, 1)
    assert (statistics.minimum, statistics.maximum) == (0.0, 3.0)
    assert statistics.mean is not None
    assert statistics.sample_variance is not None
    assert statistics.standard_error is not None
    assert_allclose(statistics.mean, 5.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.sample_variance, 7.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.standard_error, 0.8819171036881969, rtol=1e-12)
