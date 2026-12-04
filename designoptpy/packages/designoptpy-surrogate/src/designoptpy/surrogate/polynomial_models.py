# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Total-degree polynomial response surfaces fitted by least squares.

A monomial multiplies coordinates raised to nonnegative integer powers; one exponent row
lists these powers. The total degree of a monomial is the sum of its powers. The
total-degree basis of degree ``p`` holds every monomial of total degree at most ``p``:
``comb(n_dimensions + p, p)`` terms, including the constant term. This count grows
combinatorially with the dimension and the degree. Each feature column of the design
matrix evaluates one monomial. Least squares fits the coefficients that minimize the sum
of squared residuals. When the feature matrix is rank deficient, for example with fewer
rows than terms, :func:`numpy.linalg.lstsq` gives the minimum-norm coefficients.

Two budgets bound the work before any allocation. The term budget bounds the basis size.
The term count alone does not bound memory, because the feature matrix also grows with
the row count, so a byte budget bounds a row-dependent estimate of the feature arrays of
each fit and each prediction. A request above a budget raises a ``ValueError`` that names
the budget, instead of a :class:`MemoryError` or swapping after part of the work.

Large coordinates or high powers can overflow float64 (about ``1.8e308``). The model
reports such an overflow as an error that asks the user to scale the data; it does not
apply rescue arithmetic.

Examples
--------
>>> import numpy as np
>>> from designoptpy.surrogate import PolynomialSurrogate
>>> from designoptpy.surrogate.polynomial_models import polynomial_exponents
>>> polynomial_exponents(2, 2).tolist()
[[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
>>> x = np.linspace(0.0, 1.0, 6).reshape(-1, 1)
>>> model = PolynomialSurrogate(degree=2).fit(x, 1.0 + 2.0 * x - x**2)
>>> np.round(model.predict(np.array([[0.5]])).mean, 6)
array([[1.75]])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb, isqrt
from typing import Self

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.model_protocols import (
    Prediction,
    _appended_training_matrices,
    _finite_training_rows,
    _matrix,
    _real_numeric_array,
    _training_row_record,
)

_DEFAULT_MAXIMUM_POLYNOMIAL_TERMS = 100_000
# 512 MiB.
_DEFAULT_MAXIMUM_FEATURE_BYTES = 536_870_912
# Each temporary feature tile holds at most 2,097,152 float64 values (16 MiB).
_FEATURE_TILE_VALUES = 2 * 1024**2


def _checked_term_count(n_dimensions: int, degree: int, maximum_terms: int) -> int:
    """Return ``comb(n_dimensions + degree, degree)``, the basis size with the constant term.

    Raises
    ------
    ValueError
        If the count exceeds ``maximum_terms``. The message names ``maximum_terms``.
    """
    term_count = comb(n_dimensions + degree, degree)
    if term_count > maximum_terms:
        raise ValueError(
            f"polynomial basis requires {term_count} terms, exceeding maximum_terms={maximum_terms}"
        )
    return term_count


def _require_feature_byte_budget(
    n_samples: int, n_dimensions: int, n_terms: int, maximum_feature_bytes: int
) -> None:
    """Reject a feature expansion whose estimated arrays exceed the byte budget.

    The estimate is ``8 * ((2 * n_samples + 3 * n_dimensions + 2) * (n_terms - 1) +
    n_samples)`` bytes; ``n_terms - 1`` is the count of nonconstant features. Python integers
    are exact, so the estimate cannot overflow.

    Raises
    ------
    ValueError
        If the estimate exceeds ``maximum_feature_bytes``. The message names
        ``maximum_feature_bytes``.
    """
    n_features = n_terms - 1
    estimated_bytes = 8 * ((2 * n_samples + 3 * n_dimensions + 2) * n_features + n_samples)
    if estimated_bytes > maximum_feature_bytes:
        raise ValueError(
            f"estimated polynomial feature arrays require {estimated_bytes} bytes, "
            f"exceeding maximum_feature_bytes={maximum_feature_bytes}"
        )


def _finite_polynomial_features(samples: FloatArray, exponents: IntArray) -> FloatArray:
    """Return the features of a fit or a prediction, and reject an overflow.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite designs.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Exponent rows of the basis.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Finite feature matrix.

    Raises
    ------
    ValueError
        If a feature is not finite. The message names the float64 overflow and the remedy.

    Notes
    -----
    :func:`polynomial_features` returns an infinite feature on overflow. A fit cannot use it
    (least squares fails with an unrelated error), and a prediction would give an infinite
    mean, so this helper raises a clear error instead. The NumPy overflow warning is
    suppressed, so this error is the only signal.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        features = polynomial_features(samples, exponents)
    if not np.all(np.isfinite(features)):
        raise ValueError(
            "polynomial features overflow float64; scale the design coordinates before "
            "polynomial expansion"
        )
    return features


def polynomial_exponents(
    n_dimensions: int,
    degree: int,
    *,
    maximum_terms: int = _DEFAULT_MAXIMUM_POLYNOMIAL_TERMS,
) -> IntArray:
    """Return the exponent rows of the total-degree basis in graded order.

    Parameters
    ----------
    n_dimensions : int
        Positive number of input variables.
    degree : int
        Nonnegative maximum total degree.
    maximum_terms : int, default=100000
        Positive term budget. A basis with more terms raises before enumeration. Increase
        the budget explicitly for a larger basis.

    Returns
    -------
    ndarray of int, shape (n_terms, n_dimensions)
        Exponent rows sorted by total degree, then in a fixed order within a degree. Row 0
        is the constant term. The matrix uses ``8 * n_terms * n_dimensions`` bytes.

    Raises
    ------
    TypeError
        If an argument is not an integer.
    ValueError
        If ``n_dimensions`` or ``maximum_terms`` is below 1, ``degree`` is negative, or the
        basis has more than ``maximum_terms`` terms.

    Notes
    -----
    For each total degree, the function enumerates the integer compositions of that degree
    (lists of nonnegative powers with that sum). It visits only the kept monomials, not a
    larger grid of power combinations with rejected terms.
    """
    n_dimensions = validate_integer(n_dimensions, "n_dimensions", minimum=1)
    degree = validate_integer(degree, "degree", minimum=0)
    term_limit = validate_integer(maximum_terms, "maximum_terms", minimum=1)
    term_count = _checked_term_count(n_dimensions, degree, term_limit)

    rows = np.zeros((term_count, n_dimensions), dtype=np.int64)
    if degree <= 1:
        if degree == 1:
            coordinates = np.arange(n_dimensions)
            rows[coordinates + 1, coordinates] = 1
        return rows
    cursor = 1
    for total_degree in range(1, degree + 1):
        # Enumerate power combinations whose sum equals total_degree.
        # Lexicographic order compares the first different power in each combination.
        # Reverse each combination to preserve the documented order within each degree.
        # This avoids generating all independent power combinations and then rejecting
        # oversized degrees.
        positions = range(total_degree + n_dimensions - 1)
        for separators in combinations(positions, n_dimensions - 1):
            previous = -1
            column = n_dimensions - 1
            for separator in separators:
                rows[cursor, column] = separator - previous - 1
                previous = separator
                column -= 1
            rows[cursor, 0] = total_degree + n_dimensions - 2 - previous
            cursor += 1
    return rows


def polynomial_features(
    samples: FloatArray,
    exponents: IntArray,
) -> FloatArray:
    """Evaluate the monomials of the exponent rows at each sample.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite input coordinates.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Nonnegative integer powers below ``2**63``, one row per monomial.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Feature matrix of ``8 * n_samples * n_terms`` bytes. A zero power gives the factor
        1, also for a zero coordinate. Large coordinates or powers can overflow to infinity.

    Raises
    ------
    ValueError
        If ``samples`` is not finite, or ``exponents`` is not a matrix of nonnegative
        integers with one column per sample dimension.

    Notes
    -----
    The function computes in tiles of at most 2,097,152 values, so the temporary memory is
    bounded. In each dimension it computes each distinct power once per sample and multiplies
    it only into the terms that use it. This takes about ``n_samples * degree`` powers per
    dimension instead of ``n_samples * n_terms``. Each feature is the same product of the
    same powers in the same order, so neither choice changes a value.
    """
    x = _matrix(samples, "samples")
    numeric_powers = _real_numeric_array(exponents, "exponents")
    if (
        numeric_powers.ndim != 2
        or numeric_powers.shape[1] != x.shape[1]
        or np.any(~np.isfinite(numeric_powers))
        or np.any(numeric_powers < 0)
        or np.any(numeric_powers != np.floor(numeric_powers))
        or np.any(numeric_powers >= 2**63)
    ):
        raise ValueError("exponents must be a nonnegative matrix matching sample dimensions")
    powers = np.asarray(numeric_powers, dtype=np.int64)
    features = np.ones((x.shape[0], powers.shape[0]), dtype=np.float64)
    if features.size == 0:
        return features
    term_chunk = min(powers.shape[0], isqrt(_FEATURE_TILE_VALUES))
    sample_chunk = min(x.shape[0], _FEATURE_TILE_VALUES // term_chunk)
    for sample_start in range(0, x.shape[0], sample_chunk):
        sample_stop = min(sample_start + sample_chunk, x.shape[0])
        for term_start in range(0, powers.shape[0], term_chunk):
            term_stop = min(term_start + term_chunk, powers.shape[0])
            feature_tile = features[sample_start:sample_stop, term_start:term_stop]
            exponent_tile = powers[term_start:term_stop]
            for dimension in range(x.shape[1]):
                # Only the terms that use this dimension get a factor (x**0 = 1).
                used = np.flatnonzero(exponent_tile[:, dimension])
                if used.size == 0:
                    continue
                # Each distinct power of the coordinate once, gathered into its terms.
                distinct, position = np.unique(exponent_tile[used, dimension], return_inverse=True)
                coordinate_powers = np.power(
                    x[sample_start:sample_stop, dimension, None], distinct[None, :]
                )
                feature_tile[:, used] *= coordinate_powers[:, position]
    return features


@dataclass(slots=True)
class PolynomialSurrogate:
    """Fit total-degree polynomial least-squares models to all outputs.

    The fit stores an ``n_samples``-by-``n_terms`` feature matrix and takes on the order of
    ``n_samples * n_terms**2`` operations. The module docstring explains the basis and the
    budgets.

    Parameters
    ----------
    degree : int, default=2
        Nonnegative maximum total degree. Degree 0 keeps only the constant term: each
        output is predicted by its training mean (weighted mean with weights).
    maximum_terms : int, default=100000
        Positive term budget, equal to the coefficient count per output. A larger basis
        raises ``ValueError`` before enumeration.
    maximum_feature_bytes : int, default=536870912
        Positive byte budget (512 MiB) for the feature arrays of each fit and each
        prediction call. The estimate for ``n_rows`` rows is
        ``8 * ((2 * n_rows + 3 * n_dimensions + 2) * (n_terms - 1) + n_rows)`` bytes; a
        larger estimate raises ``ValueError`` before allocation. With a nonconstant term,
        the estimate is at least the size of the feature and exponent matrices. The
        coefficients, the predictions, the workspace of :func:`numpy.linalg.lstsq`, and the
        16 MiB feature tiles lie outside it. With the default, a quadratic in two variables
        (6 terms) accepts about 6.1 million rows per call. A pool of 1,000,000 rows passes
        only for at most 34 terms, for example a quadratic in six variables (28 terms).
        :func:`~designoptpy.surrogate.sampling.default_candidate_count` gives the pool size
        of the samplers. Split a larger query into row batches, or raise the budget.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training rows. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending indices of the input rows that the last fit or update kept, because all
        their values are finite. After :meth:`update`, they index
        ``[previous design_samples; new rows as passed]``. None before the first fit.
    discarded_rows : int or None
        Number of input rows of the last fit or update with a NaN or infinite value. None
        before the first fit.
    sample_weight : ndarray of shape (n_samples,) or None
        Weights of the accepted rows, as given. None for an unweighted fit.
    exponents : ndarray of int or None
        Exponent rows of the fitted basis, from :func:`polynomial_exponents`.
    coefficients : ndarray of shape (n_terms, n_measures) or None
        Fitted coefficients, one row per basis term.

    Raises
    ------
    TypeError
        If ``degree``, ``maximum_terms``, or ``maximum_feature_bytes`` is not an integer.
    ValueError
        If ``degree`` is negative, or ``maximum_terms`` or ``maximum_feature_bytes`` is
        below 1.
    """

    degree: int = 2
    maximum_terms: int = _DEFAULT_MAXIMUM_POLYNOMIAL_TERMS
    maximum_feature_bytes: int = _DEFAULT_MAXIMUM_FEATURE_BYTES
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
    sample_weight: FloatArray | None = field(default=None, init=False)
    exponents: IntArray | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Validate the degree and the budgets."""
        self.degree = validate_integer(self.degree, "degree", minimum=0)
        self.maximum_terms = validate_integer(self.maximum_terms, "maximum_terms", minimum=1)
        self.maximum_feature_bytes = validate_integer(
            self.maximum_feature_bytes, "maximum_feature_bytes", minimum=1
        )

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Fit the coefficients by ordinary or weighted least squares.

        The method checks the term budget, then the byte budget, before it enumerates the basis
        or allocates the features. A failed fit leaves the model unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.
        sample_weight : ndarray of shape (n_samples,) or None, default=None
            Nonnegative weight of each input row. Weights of rows with a NaN or infinite value
            are ignored; the kept weights must be finite with at least one positive entry. None
            gives every row the same weight.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If no training row is finite. If ``sample_weight`` is not one value per input row,
            a kept weight is negative or not finite, or no kept weight is positive. If a budget
            is exceeded. If a feature overflows float64 (``"polynomial features overflow
            float64; ..."``). If a coefficient is not finite (``"polynomial coefficients are not
            finite; ..."``); for example, a line through -1.7e308 and 1.7e308 has a slope above
            the float64 range.

        Notes
        -----
        Weighted least squares minimizes ``sum_i w_i * r_i**2`` for each output. The method
        scales each feature row and response row by ``s_i = sqrt(w_i) / max_j sqrt(w_j)`` and
        solves the ordinary problem. Only the weight ratios change the minimizer, so the
        division by the largest root weight changes no coefficient. It keeps the scaled rows no
        larger than the unscaled rows, so weights ``1e300`` give the same fit as weights 1.
        Equal weights give ``s_i = 1``, which reproduces the unweighted fit exactly. Large
        weights near a response limit make the fit accurate near that limit, where the labels of
        a classification by regression change.
        """
        x, y, weights, valid = _weighted_training_rows(design_samples, measures, sample_weight)
        n_terms = _checked_term_count(x.shape[1], self.degree, self.maximum_terms)
        _require_feature_byte_budget(x.shape[0], x.shape[1], n_terms, self.maximum_feature_bytes)
        exponents = polynomial_exponents(x.shape[1], self.degree, maximum_terms=self.maximum_terms)
        features = _finite_polynomial_features(x, exponents)
        target = y
        if weights is not None:
            root_weights = np.sqrt(weights)
            row_scale = (root_weights / np.max(root_weights))[:, None]
            # The features are private to this fit, so they are scaled in place. The
            # responses are stored below, so the scaled target is a new array.
            features *= row_scale
            target = y * row_scale
        with np.errstate(over="ignore", invalid="ignore"):
            coefficients = np.linalg.lstsq(features, target, rcond=None)[0]
        if not np.all(np.isfinite(coefficients)):
            raise ValueError(
                "polynomial coefficients are not finite; rescale the measures or the designs"
            )
        # The filtered rows and weights are new arrays owned by this fit, so they are
        # stored without another copy.
        self.coefficients = coefficients
        self.exponents = exponents
        self.design_samples = x
        self.measures = y
        self.accepted_rows, self.discarded_rows = _training_row_record(valid)
        self.sample_weight = weights
        return self

    def update(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Append observations and refit the coefficients.

        The new batch must satisfy the rules of :meth:`fit` on its own. An unfitted model fits
        the new batch only.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New training responses.
        sample_weight : ndarray of shape (n_new_samples,) or None, default=None
            Weights of the new rows, with the rules of :meth:`fit`. The previous rows keep
            their stored weights. None gives each new row the weight 1 when the model holds
            weights, and keeps an unweighted model unweighted.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If no new row is finite, the widths differ from the fitted widths, or the new
            weights are invalid. :meth:`fit` raises the other errors for the combined rows.
        """
        # Apply the rules of fit to the new batch alone: a finite row and valid weights.
        _weighted_training_rows(design_samples, measures, sample_weight)
        if self.design_samples is None or self.measures is None:
            return self.fit(design_samples, measures, sample_weight=sample_weight)
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        combined_weights = None
        if sample_weight is not None or self.sample_weight is not None:
            n_previous = self.design_samples.shape[0]
            previous = np.ones(n_previous) if self.sample_weight is None else self.sample_weight
            new = (
                np.ones(x.shape[0] - n_previous)
                if sample_weight is None
                else _real_numeric_array(sample_weight, "sample_weight")
            )
            combined_weights = np.concatenate((previous, new))
        return self.fit(x, y, sample_weight=combined_weights)

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Evaluate the fitted polynomial at query designs.

        The byte budget applies to the whole call. Split a larger query into row batches.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_measures)``, without uncertainty.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If the queries are not finite or have the wrong width. If the byte budget is
            exceeded. If a feature overflows float64 (``"polynomial features overflow float64;
            ..."``). If the mean overflows (``"prediction mean is not finite: ..."``). NumPy
            overflow warnings are suppressed, so these errors are the only signal.
        """
        if self.coefficients is None or self.exponents is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        n_terms, n_dimensions = self.exponents.shape
        _require_feature_byte_budget(x.shape[0], n_dimensions, n_terms, self.maximum_feature_bytes)
        features = _finite_polynomial_features(x, self.exponents)
        # Prediction raises the owned nonfinite-mean error when the product overflows.
        with np.errstate(over="ignore", invalid="ignore"):
            mean = features @ self.coefficients
        return Prediction(mean)


def _weighted_training_rows(
    design_samples: FloatArray,
    measures: FloatArray,
    sample_weight: FloatArray | None,
) -> tuple[FloatArray, FloatArray, FloatArray | None, BoolArray]:
    """Return the finite training rows, their weights, and the finite-row mask.

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Real training designs.
    measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
        Real responses.
    sample_weight : ndarray of shape (n_samples,) or None
        Weight of each input row, or None.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
        New array of the rows whose values are all finite.
    responses : ndarray of shape (n_finite, n_measures)
        New array of the paired responses.
    weights : ndarray of shape (n_finite,) or None
        New array of the weights of the kept rows, or None without weights.
    valid : ndarray of bool, shape (n_samples,)
        True for each kept input row.

    Raises
    ------
    ValueError
        If no row is finite, the weights are not one value per input row, a kept weight is
        negative or not finite, or no kept weight is positive.
    """
    x, y, valid = _finite_training_rows(design_samples, measures)
    if sample_weight is None:
        return x, y, None, valid
    weights = _real_numeric_array(sample_weight, "sample_weight")
    if weights.ndim != 1 or weights.shape[0] != valid.shape[0]:
        raise ValueError("sample_weight must be a vector with one weight per input row")
    retained = weights[valid]
    if not np.all(np.isfinite(retained)) or np.any(retained < 0.0):
        raise ValueError("sample_weight must be finite and nonnegative for every retained row")
    if not np.any(retained > 0.0):
        raise ValueError("sample_weight must hold a positive weight for a retained row")
    return x, y, retained, valid


__all__ = ["PolynomialSurrogate", "polynomial_exponents", "polynomial_features"]
