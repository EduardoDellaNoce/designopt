# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare ordinary and weighted least squares under noise whose size changes with the design.

Problem. The lesson draws 60 designs ``x`` uniformly on ``[0, 1]``. The noise standard
deviation ``s(x) = 0.01 + 0.99 x`` grows from 0.01 at ``x = 0`` to 1 at ``x = 1``. The
observations are ``y = 2 + 3 x + s(x) e`` with a standard normal ``e``. Noise whose variance
changes along the data is heteroscedastic noise. Each observation gets the weight
``w = 1 / s(x)^2``, its inverse noise variance: a precise observation gets a large weight.

Two runs of :func:`designoptpy.surrogate.cross_validate` fit the affine model
``y = c + b x`` (an intercept and a slope) with :class:`designoptpy.surrogate.LinearSurrogate`:

- the ordinary run fits each fold by ordinary least squares, which minimizes ``sum(r^2)``;
- the weighted run passes ``training_weights=w``. Training weights change the fit: each fold
  model minimizes ``sum(w r^2)`` over its own training rows, with only their weights.

Here ``r`` is a residual, a prediction minus its observation. Both runs use the identical
folds: row ``i`` (zero-based) belongs to fold ``(i mod 5) + 1``. Both runs also pass
``diagnostic_weights=w``. Diagnostic weights change only the scores, not the fit. The held-out
error of a fold is then the weighted root-mean-square error (RMSE)
``sqrt(sum(w_i r_i^2) / sum(w_i))`` over its held-out rows ``i``. So the two runs measure the
same error on the same rows, and only the fit differs.

Theory. Weighted least squares minimizes ``sum(w r^2)``. With ``w`` equal to the inverse noise
variance, its estimate is the best linear unbiased estimate: no other unbiased estimate that is
linear in the observations has a smaller variance. This statement is the Gauss-Markov theorem in
the form of Aitken. It assumes a full-rank affine design and uncorrelated zero-mean errors with
the stated variances. The weights let the reliable observations count more. Wrong weights can
make the fit worse than ordinary least squares.

Why a repetition study. The theorem is a statement about the spread of the estimate over many
data sets, not about one data set. With 60 observations one comparison is noisy, and other seeds
give other fold errors. For the default seed the weighted fit has the larger coefficient error on
the lesson's data set, the opposite of the expectation, while its out-of-fold weighted RMSE is
smaller. The study therefore draws ``repetitions`` new data sets from the same generator and fits
both lines to each, without cross-validation. Its mean errors show what the theorem promises: the
weighted fit is closer on average.

A call of :func:`run`, and also direct execution, prints the data model, the weighted held-out
RMSE of each fold for both runs, the out-of-fold weighted RMSE of all rows, the largest
coefficient error ``max(|c - 2|, |b - 3|)`` of each all-rows model, and the summary of the
repetition study. It records this console output in a new
``RESULTS/surrogate_weighted_cross_validation/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The lesson draws no
figure.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import CrossValidationResult, LinearSurrogate, cross_validate

TRUE_INTERCEPT: Final = 2.0
"""Intercept ``c`` of the true line ``y = 2 + 3 x``."""

TRUE_SLOPE: Final = 3.0
"""Slope ``b`` of the true line ``y = 2 + 3 x``."""

_NUMBER_FOLDS: Final = 5


def noise_standard_deviation(designs: FloatArray) -> FloatArray:
    """Return the noise standard deviation ``s(x) = 0.01 + 0.99 x`` of each design.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 1)
        Designs, one per row, normally in ``[0, 1]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Standard deviation of the observation noise, from 0.01 at ``x = 0`` to 1 at ``x = 1``.
    """
    return 0.01 + 0.99 * designs[:, 0]


def observations(
    number_samples: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Draw one data set of the lesson: designs, noisy observations, and inverse-variance weights.

    The function draws the designs with ``rng.random((number_samples, 1))`` and then the noise
    with ``rng.standard_normal(number_samples)``.

    Parameters
    ----------
    number_samples : int
        Positive number of observations.
    rng : numpy.random.Generator
        Generator of the designs and the noise. It advances.

    Returns
    -------
    designs : ndarray of shape (number_samples, 1)
        Designs ``x``, uniform on ``[0, 1)``.
    measures : ndarray of shape (number_samples, 1)
        Observations ``y = 2 + 3 x + s(x) e`` with a standard normal ``e``.
    weights : ndarray of shape (number_samples,)
        Inverse noise variances ``w = 1 / s(x)^2``, from 1 to 10,000.
    """
    designs = rng.random((number_samples, 1))
    deviation = noise_standard_deviation(designs)
    noise = deviation * rng.standard_normal(number_samples)
    measures = (TRUE_INTERCEPT + TRUE_SLOPE * designs[:, 0] + noise)[:, None]
    return designs, measures, 1.0 / deviation**2


def _largest_coefficient_error(model: LinearSurrogate) -> float:
    """Return ``max(|c - 2|, |b - 3|)`` for a fitted line ``y = c + b x``.

    Parameters
    ----------
    model : LinearSurrogate
        Fitted affine model of one design variable and one measure.

    Returns
    -------
    float
        Largest absolute difference between a fitted and a true coefficient, nonnegative.

    Raises
    ------
    RuntimeError
        If the model holds no coefficients.
    """
    coefficients = model.coefficients
    if coefficients is None:
        raise RuntimeError("the fitted linear model must report its coefficients")
    true_coefficients = np.array([TRUE_INTERCEPT, TRUE_SLOPE])
    return float(np.max(np.abs(coefficients[:, 0] - true_coefficients)))


@dataclass(frozen=True, slots=True, eq=False)
class WeightedCrossValidationComparison(ImmutableArrayRecord):
    """Store both cross-validation runs, their fold errors, and the repetition study.

    Attributes
    ----------
    ordinary : CrossValidationResult
        Cross-validation of the ordinary least-squares fit, scored with the diagnostic
        weights. ``model`` is the all-rows ordinary fit.
    weighted : CrossValidationResult
        Cross-validation of the weighted least-squares fit (training weights ``w``), scored
        with the same diagnostic weights on the same folds. ``model`` is the all-rows weighted
        fit.
    ordinary_fold_rmse, weighted_fold_rmse : ndarray of shape (5,)
        Weighted held-out RMSE of each fold, in fold order, nonnegative.
    ordinary_coefficient_error, weighted_coefficient_error : float
        ``max(|c - 2|, |b - 3|)`` of the all-rows model of each run, nonnegative.
    repeated_ordinary_errors, repeated_weighted_errors : ndarray of shape (repetitions,)
        The same coefficient error for each new data set of the repetition study, fitted
        without cross-validation. Empty when ``repetitions`` is 0.
    """

    ordinary: CrossValidationResult
    weighted: CrossValidationResult
    ordinary_fold_rmse: FloatArray
    weighted_fold_rmse: FloatArray
    ordinary_coefficient_error: float
    weighted_coefficient_error: float
    repeated_ordinary_errors: FloatArray
    repeated_weighted_errors: FloatArray


def run(
    *,
    number_samples: int = 60,
    repetitions: int = 100,
    rng: np.random.Generator | int | None = 8,
    results_folder: str | Path | None = "RESULTS",
) -> WeightedCrossValidationComparison:
    """Cross-validate ordinary and weighted line fits on identical folds, then repeat the fits.

    The function draws one data set with :func:`observations`. It cross-validates
    :class:`designoptpy.surrogate.LinearSurrogate` twice on the fixed folds
    ``(i mod 5) + 1``: without and with ``training_weights=w``, both with
    ``diagnostic_weights=w``. It prints the weighted held-out RMSE of each fold, the out-of-fold
    weighted RMSE of all rows, and the largest coefficient error of each all-rows model. Then it
    draws ``repetitions`` new data sets from the same generator, fits both lines to each, and
    prints the mean errors and how often the weighted fit was closer.

    Parameters
    ----------
    number_samples : int, default=60
        Number of observations per data set, an integer of at least 10. Each of the five
        training folds then holds at least 8 rows for the 2 coefficients.
    repetitions : int, default=100
        Number of new data sets of the repetition study, an integer of at least 0. Zero skips
        the study.
    rng : numpy.random.Generator, int, or None, default=8
        Source of the random generator of all data sets, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator is
        used directly and advances, and None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_weighted_cross_validation/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    WeightedCrossValidationComparison
        Both cross-validation records, the fold errors, the coefficient errors, and the
        errors of the repetition study.

    Raises
    ------
    TypeError
        If a count is not an integer, or if ``rng`` is not a Generator, an integer seed, or
        None. A Boolean is not an integer.
    ValueError
        If a count lies below its minimum, or if ``rng`` is a negative integer seed. The checks
        run before the run folder is created, so an invalid input writes no file.
    RuntimeError
        If a cross-validation record holds no all-rows linear model. This cannot occur with
        the default all-rows refit of :func:`designoptpy.surrogate.cross_validate`.

    Notes
    -----
    The fixed fold labels are never shuffled, so both runs hold out the same rows. The weights
    lie between 1 and 10,000. The weighted fit therefore follows the precise observations near
    ``x = 0`` closely and gives little influence to the noisy observations near ``x = 1``.
    The repetition study counts a data set as closer for the weighted fit when its coefficient
    error is strictly smaller.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=10)
    repetitions = validate_integer(repetitions, "repetitions", minimum=0)
    generator = np.random.default_rng(rng)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_weighted_cross_validation", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        designs, measures, weights = observations(number_samples, generator)
        # Row i belongs to fold (i mod 5) + 1. Explicit labels are never shuffled.
        folds = np.arange(number_samples) % _NUMBER_FOLDS + 1
        print(
            f"Data: {number_samples} designs x uniform on [0, 1); y = 2 + 3 x + s(x) e with "
            "standard normal e and noise standard deviation s(x) = 0.01 + 0.99 x; "
            "weights w = 1 / s(x)^2; row i belongs to fold (i mod 5) + 1.",
            flush=True,
        )

        # Both runs score the held-out rows with the same diagnostic weights; only the second
        # run also weights each fold fit with the training weights of its own rows.
        ordinary = cross_validate(
            LinearSurrogate,
            designs,
            measures,
            data_validation_partition=folds,
            diagnostic_weights=weights,
        )
        weighted = cross_validate(
            LinearSurrogate,
            designs,
            measures,
            data_validation_partition=folds,
            diagnostic_weights=weights,
            training_weights=weights,
        )
        ordinary_fold_rmse = np.array([metrics.rmse[0] for metrics in ordinary.fold_metrics])
        weighted_fold_rmse = np.array([metrics.rmse[0] for metrics in weighted.fold_metrics])
        print(
            "Weighted held-out RMSE of each fold (same folds, same diagnostic weights):",
            flush=True,
        )
        print(f"  {'fold':>4}  {'ordinary fit':>12}  {'weighted fit':>12}", flush=True)
        for fold, (ordinary_rmse, weighted_rmse) in enumerate(
            zip(ordinary_fold_rmse, weighted_fold_rmse, strict=True), start=1
        ):
            print(f"  {fold:>4}  {ordinary_rmse:>12.3g}  {weighted_rmse:>12.3g}", flush=True)
        print(
            f"Out-of-fold weighted RMSE of all {number_samples} rows: "
            f"ordinary fit {ordinary.metrics.rmse[0]:.3g}, "
            f"weighted fit {weighted.metrics.rmse[0]:.3g}",
            flush=True,
        )

        ordinary_model = ordinary.model
        weighted_model = weighted.model
        if not isinstance(ordinary_model, LinearSurrogate) or not isinstance(
            weighted_model, LinearSurrogate
        ):
            raise RuntimeError("cross_validate must return the all-rows linear model")
        ordinary_error = _largest_coefficient_error(ordinary_model)
        weighted_error = _largest_coefficient_error(weighted_model)
        print(
            "Largest coefficient error max(|c - 2|, |b - 3|) of the all-rows models: "
            f"ordinary {ordinary_error:.3g}, weighted {weighted_error:.3g}",
            flush=True,
        )

        # The repetition study: new data sets from the same generator, two plain fits each.
        repeated_ordinary = np.empty(repetitions)
        repeated_weighted = np.empty(repetitions)
        for repetition in range(repetitions):
            new_designs, new_measures, new_weights = observations(number_samples, generator)
            repeated_ordinary[repetition] = _largest_coefficient_error(
                LinearSurrogate().fit(new_designs, new_measures)
            )
            repeated_weighted[repetition] = _largest_coefficient_error(
                LinearSurrogate().fit(new_designs, new_measures, sample_weight=new_weights)
            )
        if repetitions > 0:
            closer = int(np.count_nonzero(repeated_weighted < repeated_ordinary))
            print(
                f"Over {repetitions} new data sets: mean largest coefficient error "
                f"ordinary {repeated_ordinary.mean():.3g}, "
                f"weighted {repeated_weighted.mean():.3g}; "
                f"the weighted fit was closer in {closer} data sets.",
                flush=True,
            )
            print(
                "One data set can favor either fit. The Gauss-Markov theorem describes the spread "
                "of the estimates over many data sets.",
                flush=True,
            )
    return WeightedCrossValidationComparison(
        ordinary,
        weighted,
        ordinary_fold_rmse,
        weighted_fold_rmse,
        ordinary_error,
        weighted_error,
        repeated_ordinary,
        repeated_weighted,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare ordinary and weighted cross-validation under heteroscedastic noise and "
            "record the run below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
