# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the replicate statistics of batch studies: means, variances, and standard errors.

``None`` marks an unavailable outcome and is counted apart. NaN and infinity are malformed
outcomes and raise. The paired statistics summarize ``case - reference`` per replicate.
The cases match the reference vector file ``G205-replicate-statistics.json`` of the plan.
"""

from __future__ import annotations

import math

import pytest
from numpy.testing import assert_allclose

from designoptpy.sso import descriptive_statistics, paired_difference_statistics


def test_descriptive_statistics_match_hand_computed_moments() -> None:
    """Four observations and an offset spread give the hand-computed moments.

    No inputs.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    ``[1, 2, 3, 4]`` has the mean 2.5 and the squared deviations 2.25, 0.25, 0.25, and 2.25,
    which sum to 5. The divisor ``n - 1 = 3`` gives the sample variance 5/3, and the standard
    error is ``sqrt(5/3) / sqrt(4) = 0.6454972243679028``. The offset values
    ``1e9 + 1, 1e9 + 2, 1e9 + 3`` have the deviations -1, 0, and 1, so their variance is 1.0
    exactly when the recurrence centers at the first value.

    Regression: a biased divisor or cancellation at large offsets.
    """
    statistics = descriptive_statistics([1.0, 2.0, 3.0, 4.0])
    assert (statistics.count, statistics.missing) == (4, 0)
    assert (statistics.minimum, statistics.maximum) == (1.0, 4.0)
    assert statistics.mean is not None
    assert statistics.sample_variance is not None
    assert statistics.standard_error is not None
    assert_allclose(statistics.mean, 2.5, rtol=1e-12)
    assert_allclose(statistics.sample_variance, 5.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.standard_error, 0.6454972243679028, rtol=1e-12)
    offset = descriptive_statistics([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
    assert offset.sample_variance == 1.0


def test_unavailable_observations_are_counted_not_averaged() -> None:
    """``None`` adds to ``missing``, and one or zero observations give no variance.

    No inputs.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    ``[None, 5.0]`` holds one available observation: its mean is 5.0, but one value cannot
    estimate a variation, so the variance and the standard error are ``None``. An empty
    input has no estimate at all.

    Regression: unavailable outcomes treated as zero, or a zero variance from one value.
    """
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
    [
        ([1.0, math.nan], ValueError, "statistical observations must be finite or unavailable"),
        ([math.inf], ValueError, "statistical observations must be finite or unavailable"),
        ([1.0, True], TypeError, "statistical observations must be real numbers or None"),
    ],
)
def test_nonfinite_or_boolean_observations_are_rejected(
    values: list[float | None], error: type[Exception], message: str
) -> None:
    """NaN and infinity raise ``ValueError`` and a Boolean raises ``TypeError``.

    Parameters
    ----------
    values : list[float | None]
        Observations with one malformed entry.
    error : type[Exception]
        Expected exception type.
    message : str
        Exact expected message, shared with DesignOptRs.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    NaN in an outcome is a defect, not a missing run. A Boolean is a truth value, not a
    measured outcome, although Python treats it as an integer.

    Regression: NaN silently dropped as unavailable.
    """
    with pytest.raises(error, match=f"^{message}$"):
        descriptive_statistics(values)


def test_paired_differences_skip_incomplete_pairs() -> None:
    """Pairs with an unavailable member are missing; the others give ``case - reference``.

    No inputs.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    The pairs ``(3, 1), (5, 2), (None, 4), (7, 7)`` give the differences 2, 3, unavailable,
    and 0. Their mean is 5/3, their sample variance is
    ``((1/3)**2 + (4/3)**2 + (5/3)**2) / 2 = 7/3``, and the standard error is
    ``sqrt(7/9) = 0.8819171036881969``. The recurrence gives 1.6666666666666665 and
    2.333333333333333, one unit in the last place below the correctly rounded values, so
    the comparison uses a relative tolerance. Counts and extremes are exact.

    Regression: incomplete pairs paired with the wrong replicate.
    """
    statistics = paired_difference_statistics([(3.0, 1.0), (5.0, 2.0), (None, 4.0), (7.0, 7.0)])
    assert (statistics.count, statistics.missing) == (3, 1)
    assert (statistics.minimum, statistics.maximum) == (0.0, 3.0)
    assert statistics.mean is not None
    assert statistics.sample_variance is not None
    assert statistics.standard_error is not None
    assert_allclose(statistics.mean, 5.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.sample_variance, 7.0 / 3.0, rtol=1e-12)
    assert_allclose(statistics.standard_error, 0.8819171036881969, rtol=1e-12)
