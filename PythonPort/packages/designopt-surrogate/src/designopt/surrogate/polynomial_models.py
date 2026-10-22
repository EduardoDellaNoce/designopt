"""Fit and predict total-degree polynomial response models.

Enumerate only retained exponent combinations and evaluate their monomial features.
An enumeration budget bounds the number of basis terms. Features use fixed-size tiles.
This module depends on core arrays and shared model interfaces.

A monomial multiplies variables raised to nonnegative integer powers. Total degree is
the sum of those powers.
A basis is the set of monomials used by the fitted model. Tiles are small blocks of
temporary feature calculations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb, isqrt
from typing import Self

import numpy as np

from designopt.core.arrays import FloatArray, IntArray
from designopt.core.validation import validate_integer
from designopt.surrogate.model_protocols import (
    Prediction,
    _appended_training_matrices,
    _matrix,
    _real_numeric_array,
    _training_matrices,
)

_DEFAULT_MAXIMUM_POLYNOMIAL_TERMS = 100_000
# Each temporary feature tile holds at most 2,097,152 float64 values (16 MiB).
_FEATURE_TILE_VALUES = 2 * 1024**2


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
    Enumerate nonnegative integer compositions for each total degree. This visits
    retained monomials directly instead of a larger Cartesian grid with rejected terms.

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
    term_count = comb(n_dimensions + degree, degree)
    if term_count > term_limit:
        raise ValueError(
            f"polynomial basis requires {term_count} terms, exceeding maximum_terms={term_limit}"
        )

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
    Raise each input coordinate to its monomial exponent and multiply across dimensions.
    Tile feature calculations so each temporary power tile holds at most 2,097,152 values.
    Tiling does not change any feature value, because each value is the same product
    over dimensions in the same order. The returned matrix stores
    ``8 * n_samples * n_terms`` bytes.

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
                if not np.any(exponent_tile[:, dimension]):
                    continue
                feature_tile *= np.power(
                    x[sample_start:sample_stop, dimension, None],
                    exponent_tile[None, :, dimension],
                )
    return features


@dataclass(slots=True)
class PolynomialSurrogate:
    """Fit total-degree polynomial least-squares models to multiple outputs.

    ``maximum_terms`` is the enumeration budget for the basis, which has
    ``comb(n_dimensions + degree, degree)`` terms. Fitting stores an
    ``n_samples``-by-``n_terms`` feature matrix, ``8 * n_samples * n_terms`` bytes, and
    the least-squares solve takes on the order of ``n_samples * n_terms**2`` operations.

    Parameters
    ----------
    degree : int, default=2
        Nonnegative maximum total degree.
    maximum_terms : int, default=100000
        Positive enumeration budget for the basis.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    exponents : ndarray of int or None
        Exponent rows of the fitted basis, from :func:`polynomial_exponents`.
    coefficients : ndarray of shape (n_terms, n_measures) or None
        Fitted coefficients, one row per basis term.

    Raises
    ------
    TypeError
        If ``degree`` or ``maximum_terms`` is not an integer.
    ValueError
        If ``degree`` is negative or ``maximum_terms`` is below one.

    Notes
    -----
    A monomial multiplies coordinates raised to integer powers. Total degree is the sum
    of those powers. Least squares fits coefficients by minimizing squared response
    errors. When the feature matrix is rank deficient, for example with fewer samples
    than terms, :func:`numpy.linalg.lstsq` returns the minimum-norm coefficients.
    """

    degree: int = 2
    maximum_terms: int = _DEFAULT_MAXIMUM_POLYNOMIAL_TERMS
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    exponents: IntArray | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.degree = validate_integer(self.degree, "degree", minimum=0)
        self.maximum_terms = validate_integer(self.maximum_terms, "maximum_terms", minimum=1)

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit total-degree polynomial coefficients by least squares.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This fitted polynomial model.

        Raises
        ------
        ValueError
            If no training row is finite or the basis exceeds ``maximum_terms``.

        Notes
        -----
        Construct the total-degree monomial basis and solve multi-output least squares
        for its coefficients. Check the term budget before feature allocation.

        A monomial multiplies coordinates raised to integer powers. Total degree is the
        sum of those powers.
        Least squares chooses coefficients that minimize squared prediction errors.
        """
        x, y = _training_matrices(design_samples, measures)
        exponents = polynomial_exponents(x.shape[1], self.degree, maximum_terms=self.maximum_terms)
        features = polynomial_features(x, exponents)
        self.coefficients = np.linalg.lstsq(features, y, rcond=None)[0]
        self.exponents = exponents
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and refit polynomial coefficients.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New training responses.

        Returns
        -------
        Self
            This refitted polynomial model.

        Raises
        ------
        ValueError
            If no new row is finite, the new data widths differ from the fitted widths, or
            the basis exceeds ``maximum_terms``.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        return self.fit(x, y)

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
            If the queries are not finite or their width differs from the fitted width.
        """
        if self.coefficients is None or self.exponents is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        features = polynomial_features(x, self.exponents)
        return Prediction(features @ self.coefficients)


__all__ = ["PolynomialSurrogate", "polynomial_exponents", "polynomial_features"]
