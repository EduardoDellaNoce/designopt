# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit and predict total-degree polynomial response models.

The module enumerates only retained exponent combinations and evaluates their monomial
features.
An enumeration budget bounds the number of basis terms. A byte budget bounds the
estimated model-owned feature arrays of each fit and prediction. Features use fixed-size
tiles. This module depends on core arrays and shared model interfaces.

A monomial multiplies variables raised to nonnegative integer powers. Total degree is
the sum of those powers.
A basis is the set of monomials used by the fitted model. Tiles are small blocks of
temporary feature calculations.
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
    """Count the basis terms and reject a basis above the term budget.

    Parameters
    ----------
    n_dimensions : int
        Validated positive number of input variables.
    degree : int
        Validated nonnegative maximum total degree.
    maximum_terms : int
        Validated positive term budget.

    Returns
    -------
    int
        ``comb(n_dimensions + degree, degree)``, the number of monomials with total degree
        at most ``degree``, including the constant term.

    Raises
    ------
    ValueError
        If the term count exceeds ``maximum_terms``. The message names ``maximum_terms``.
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
    """Reject a feature expansion whose estimated model-owned arrays exceed the byte budget.

    Parameters
    ----------
    n_samples : int
        Nonnegative number of design rows to expand.
    n_dimensions : int
        Positive number of input variables.
    n_terms : int
        Positive basis term count, including the constant term.
    maximum_feature_bytes : int
        Validated positive byte budget.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If ``8 * ((2 * n_samples + 3 * n_dimensions + 2) * (n_terms - 1) + n_samples)``
        exceeds ``maximum_feature_bytes``. The message names ``maximum_feature_bytes``.

    Notes
    -----
    The estimate counts 8 bytes per value, and ``n_terms - 1`` is the number of
    nonconstant monomials (features). Python integers are exact, so the estimate cannot
    overflow.
    """
    n_features = n_terms - 1
    estimated_bytes = 8 * ((2 * n_samples + 3 * n_dimensions + 2) * n_features + n_samples)
    if estimated_bytes > maximum_feature_bytes:
        raise ValueError(
            f"estimated polynomial feature arrays require {estimated_bytes} bytes, "
            f"exceeding maximum_feature_bytes={maximum_feature_bytes}"
        )


def _finite_polynomial_features(samples: FloatArray, exponents: IntArray) -> FloatArray:
    """Evaluate the monomial features of a fit or a prediction and reject an overflow.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major design coordinates.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Exponent rows of the basis, from :func:`polynomial_exponents`.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Finite monomial feature matrix.

    Raises
    ------
    ValueError
        If a feature is not finite. The message names the float64 overflow and the
        remedy.

    Notes
    -----
    A power of a large coordinate can leave the float64 range (about ``1.8e308``), for
    example ``(1e200)**2``. The public :func:`polynomial_features` then returns an
    infinite feature, as documented. A fit or a prediction cannot use such a feature:
    least squares would fail with an unrelated singular-value error, and a product would
    give an infinite mean. The NumPy overflow warning is suppressed, so the owned error
    is the only signal. Policy: data outside ordinary magnitudes get an owned error,
    not rescue arithmetic.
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
    """Return total-degree polynomial exponents in graded order.

    Parameters
    ----------
    n_dimensions : int
        Positive number of input variables.
    degree : int
        Maximum nonnegative total polynomial degree.
    maximum_terms : int, default=100000
        Enumeration budget for the basis. The basis has ``comb(n_dimensions + degree,
        degree)`` terms, a count that grows combinatorially with both arguments. A larger
        basis raises ValueError before enumeration. Increase the budget explicitly for a
        larger basis.

    Returns
    -------
    ndarray of int, shape (n_terms, n_dimensions)
        Exponent vectors sorted first by total degree and then in a fixed order within
        a degree. The order is deterministic (reproducible for the same inputs). Row 0
        is the constant term.

    Raises
    ------
    TypeError
        If ``n_dimensions``, ``degree``, or ``maximum_terms`` is not an integer.
    ValueError
        If ``n_dimensions`` or ``maximum_terms`` is below one, ``degree`` is negative, or the
        basis has more than ``maximum_terms`` terms.

    Notes
    -----
    The function enumerates nonnegative integer compositions for each total degree. This
    visits retained monomials directly instead of a larger Cartesian grid with rejected
    terms.

    A monomial multiplies coordinates raised to integer powers. Total degree is the sum
    of those powers.
    An integer composition lists nonnegative powers with a specified sum. Graded order
    groups terms by total degree.
    Constant and linear bases use direct allocation after the same budget check.
    The returned matrix stores ``8 * n_terms * n_dimensions`` bytes.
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
    """Evaluate monomials described by exponent rows.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major (one row per sample) input coordinates.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Nonnegative integer power of each input variable in each monomial, below
        ``2**63``.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Monomial feature matrix. A zero power contributes the factor 1, including for a
        zero coordinate. Large coordinates or powers can overflow to infinity.

    Raises
    ------
    ValueError
        If ``samples`` is not finite, or ``exponents`` is not a matrix of nonnegative
        integers with one column per sample dimension.

    Notes
    -----
    The function raises each input coordinate to its monomial exponent and multiplies
    across dimensions. It tiles feature calculations so each temporary power tile holds
    at most 2,097,152 values. Tiling does not change any feature value, because each
    value is the same product over dimensions in the same order. The returned matrix
    stores ``8 * n_samples * n_terms`` bytes.

    For each dimension, only the terms with a nonzero exponent receive a factor, because
    a zero power contributes exactly 1. The function evaluates each distinct exponent of
    the dimension once per sample and gathers the powers into the terms that use it. A
    term of total degree ``k`` uses at most ``k`` dimensions, so this evaluates about
    ``n_samples * degree`` powers per dimension instead of ``n_samples * n_terms``. Each
    feature is still the same product of the same powers in the same order.

    A monomial multiplies coordinates raised to the powers in one exponent row.
    Each feature column evaluates one monomial. A tile is a small block calculated with
    bounded temporary storage. Array operations evaluate many samples and terms
    together; this is vectorization within each tile. Length-one axes, called singleton
    dimensions, let NumPy broadcast samples against exponent rows.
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
    """Fit total-degree polynomial least-squares models to multiple outputs.

    ``maximum_terms`` is the enumeration budget for the basis, which has
    ``comb(n_dimensions + degree, degree)`` terms. Fitting stores an
    ``n_samples``-by-``n_terms`` feature matrix, ``8 * n_samples * n_terms`` bytes, and
    the least-squares solve takes on the order of ``n_samples * n_terms**2`` operations.
    ``maximum_feature_bytes`` bounds the estimated model-owned arrays of each fit and of
    each prediction call before the features are allocated.

    Parameters
    ----------
    degree : int, default=2
        Nonnegative maximum total degree. Degree 0 keeps only the constant term, so the
        fit is the constant mean model: each output's prediction is its training mean.
    maximum_terms : int, default=100000
        Positive enumeration budget for the basis. It counts every basis term,
        including the constant (intercept) term, so it equals the coefficient count per
        output. A basis with more terms raises ``ValueError`` before enumeration.
    maximum_feature_bytes : int, default=536870912
        Positive budget, in bytes, for the estimated model-owned feature arrays (512 MiB by
        default). Each fit and each prediction call estimates
        ``8 * ((2 * n_rows + 3 * n_dimensions + 2) * (n_terms - 1) + n_rows)`` bytes for
        its ``n_rows`` design rows. A larger estimate raises ``ValueError`` before the
        features are allocated.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending zero-based indices of the input rows that the last fit or update kept,
        because every design and measure value of the row is finite. After :meth:`fit`,
        they index the rows passed to it. After :meth:`update` of a fitted model, they
        index ``[previous design_samples; new rows as passed]``, so the previous rows are
        ``0 .. n_previous - 1``. None before the first successful fit. A failed fit or
        update keeps the previous value.
    discarded_rows : int or None
        Number of input rows of the last fit or update that held a NaN or infinite value.
        The discarded indices are the complement of ``accepted_rows`` in
        ``range(accepted_rows.size + discarded_rows)``. None before the first successful
        fit.
    sample_weight : ndarray of shape (n_samples,) or None
        Observation weights of the accepted training rows, as supplied. None for an
        unweighted fit.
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
        below one.

    Notes
    -----
    A monomial multiplies coordinates raised to integer powers. Total degree is the sum
    of those powers. Least squares fits coefficients by minimizing squared response
    errors. When the feature matrix is rank deficient, for example with fewer samples
    than terms, :func:`numpy.linalg.lstsq` returns the minimum-norm coefficients.

    The term count alone does not bound memory, because the feature matrix also grows
    with the number of rows. For example, 100,000 query rows with a 1,000-term basis need
    about 800 MB of features. The byte budget therefore checks a row-dependent estimate
    before allocation. A request above the budget raises a ``ValueError`` that names
    ``maximum_feature_bytes``, instead of a :class:`MemoryError` or swapping after part
    of the work.

    With the default budget, a quadratic basis in two variables (6 terms) accepts up to
    about 6.1 million rows per call. A candidate pool of 1,000,000 rows passes only for a
    basis of at most 34 terms, for example a quadratic in six variables (28 terms). The
    samplers use this pool size by default for up to 15 variables. Split a larger query
    into row batches, or raise the budget explicitly.

    When the basis has a nonconstant term, the estimate is at least the size of the
    feature matrix, ``8 * n_rows * n_terms`` bytes, plus the size of the exponent matrix,
    ``8 * n_terms * n_dimensions`` bytes. It is therefore conservative for these two
    arrays, which grow with the row count and the basis size. The coefficients,
    the predictions, the least-squares workspace of :func:`numpy.linalg.lstsq`, and the
    16 MiB feature tiles lie outside the estimate. The model applies the byte check to
    each fit and each prediction call.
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
        """Validate polynomial degree and feature-expansion budgets.

        No call-time inputs.

        The method reads ``degree``, ``maximum_terms``, and ``maximum_feature_bytes``.
        Degree is a nonnegative integer; term and byte budgets are positive integers.
        The method normalizes them through the shared integer validator. Actual expansion
        size depends on the training dimension and is checked when the polynomial basis
        is built.

        Returns
        -------
        None
            No return value.
        """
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
        """Fit total-degree polynomial coefficients by ordinary or weighted least squares.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.
        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative observation weights, one per input row. The weights of rows
            removed for NaN or infinite data are ignored. The retained weights must be
            finite and hold at least one positive entry. None (default) gives every row
            the same weight.

        Returns
        -------
        Self
            This fitted polynomial model.

        Raises
        ------
        ValueError
            If no training row is finite. If ``sample_weight`` is not a vector with one
            entry per input row, or a retained weight is negative or not finite, or no
            retained weight is positive. If the basis exceeds ``maximum_terms``. If the
            estimated feature arrays of the finite training rows exceed
            ``maximum_feature_bytes``. If a monomial feature overflows float64
            (``"polynomial features overflow float64; ..."``). If a fitted coefficient is
            not finite (``"polynomial coefficients are not finite; ..."``).

        Notes
        -----
        The method constructs the total-degree monomial basis and solves multi-output
        least squares for its coefficients. It checks the term budget first and the byte
        budget second, both before the exponent enumeration and the feature allocation.
        It rejects an overflowing feature before the least-squares solve.

        Weighted least squares minimizes ``sum_i w_i * r_i**2`` for each output residual
        ``r``. The method multiplies each feature row and response row by
        ``s_i = sqrt(w_i) / max_j sqrt(w_j)`` and solves the ordinary minimum-norm problem
        of the scaled rows. Only the weight ratios change the minimizer, so the division
        by the largest root weight changes no coefficient. It keeps the scaled rows at
        most the size of the unscaled rows, so large weights cannot overflow: weights
        ``1e300`` give the same fit as weights 1. Equal weights give ``s_i = 1`` exactly,
        so they reproduce the unweighted fit bit for bit. Weights large near a response
        limit give a fit that is accurate near that limit, where the labels of a
        classification by regression change.

        A fit whose coefficients overflow raises at once. For example, a line through the
        responses -1.7e308 and 1.7e308 at the designs 0 and 1 has the slope 3.4e308, above
        the largest float64 value. Without this check, the nonfinite coefficient would
        appear only at prediction.

        A monomial multiplies coordinates raised to integer powers. Total degree is the
        sum of those powers.
        Least squares chooses coefficients that minimize squared prediction errors.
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
        """Append compatible observations and refit polynomial coefficients.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New training responses.
        sample_weight : ndarray of shape (n_new_samples,), optional
            Weights of the new rows, with the rules of :meth:`fit`. The retained rows keep
            their stored weights. None gives each new row the weight 1 when the model holds
            weights, and keeps an unweighted model unweighted.

        Returns
        -------
        Self
            This refitted polynomial model.

        Raises
        ------
        ValueError
            If no new row is finite. If the new data widths differ from the fitted
            widths. If the new weights are invalid. If the basis exceeds
            ``maximum_terms``. If the estimated feature arrays of all retained rows exceed
            ``maximum_feature_bytes``. If a fitted coefficient is not finite.

        Notes
        -----
        The combined data keep the new rows as passed, so the weights stay aligned with
        them. :meth:`fit` then removes rows with NaN or infinite values and ignores their
        weights. The new batch is first checked on its own, so it must hold a finite row
        with a positive weight.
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

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite sample-major (one row per sample) query designs.

        Returns
        -------
        Prediction
            Polynomial means of shape ``(n_samples, n_measures)`` without uncertainty.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries are not finite. If their width differs from the fitted width.
            If the estimated feature arrays of the query rows exceed
            ``maximum_feature_bytes``. If a monomial feature overflows float64
            (``"polynomial features overflow float64; ..."``). If the product of finite
            features and coefficients overflows (``"prediction mean is not finite: ..."``).

        Notes
        -----
        The byte check covers this whole call before the features are allocated. Split a
        larger query into row batches when it exceeds the budget. NumPy overflow warnings
        are suppressed, so the owned error is the only signal.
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
    """Keep the finite training rows and their observation weights.

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Real training designs.
    measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
        Real responses paired with the designs.
    sample_weight : ndarray of shape (n_samples,) or None
        Observation weights, one per input row, or None.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
        Rows whose design and response values are all finite.
    responses : ndarray of shape (n_finite, n_measures)
        The paired responses.
    weights : ndarray of shape (n_finite,) or None
        Weights of the retained rows, or None without weights.
    valid : ndarray of bool, shape (n_samples,)
        True for each retained input row.

    Raises
    ------
    ValueError
        If no row is finite, the weights are not a vector with one entry per input row,
        or a retained weight is negative or not finite, or no retained weight is positive.

    Notes
    -----
    One finite-row mask selects the designs, the responses, and the weights. The three
    results are new float64 arrays, because Boolean indexing always copies.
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
