"""Bounded total-degree polynomial surrogate models.

Exponent enumeration and feature construction are output-proportional and use
explicit resource limits. This capability module depends only on core arrays
and the shared surrogate model contracts.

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
from designopt.surrogate.model_protocols import (
    Prediction,
    _matrix,
    _positive_integer,
    _training_matrices,
)

_DEFAULT_MAXIMUM_POLYNOMIAL_TERMS = 100_000
_DEFAULT_MAXIMUM_EXPONENT_BYTES = 64 * 1024**2
_DEFAULT_MAXIMUM_FEATURE_MATRIX_BYTES = 512 * 1024**2
_DEFAULT_FEATURE_WORKING_BYTES = 16 * 1024**2


def polynomial_exponents(
    n_dimensions: int,
    degree: int,
    *,
    maximum_terms: int = _DEFAULT_MAXIMUM_POLYNOMIAL_TERMS,
    maximum_bytes: int = _DEFAULT_MAXIMUM_EXPONENT_BYTES,
) -> IntArray:
    """Return total-degree polynomial exponents in deterministic graded order.

    Parameters
    ----------
    n_dimensions : int
        Positive number of input variables.
    degree : int
        Maximum nonnegative total polynomial degree.
    maximum_terms : int, default=100000
        Largest basis that may be materialized. Increase this value explicitly
        when a larger basis has been reviewed for the available resources.
    maximum_bytes : int, default=67108864
        Maximum bytes occupied by the returned exponent matrix.

    Returns
    -------
    ndarray of int, shape (n_terms, n_dimensions)
        Exponent vectors sorted first by total degree and then deterministically
        within a degree.
    """
    if (
        isinstance(n_dimensions, bool)
        or not isinstance(n_dimensions, int)
        or n_dimensions < 1
        or isinstance(degree, bool)
        or not isinstance(degree, int)
        or degree < 0
    ):
        raise ValueError("n_dimensions must be positive and degree nonnegative")
    term_limit = _positive_integer(maximum_terms, "maximum_terms")
    byte_limit = _positive_integer(maximum_bytes, "maximum_bytes")
    term_count = comb(n_dimensions + degree, degree)
    required_bytes = term_count * n_dimensions * np.dtype(np.int64).itemsize
    if term_count > term_limit:
        raise ValueError(
            f"polynomial basis requires {term_count} terms, exceeding maximum_terms={term_limit}"
        )
    if required_bytes > byte_limit:
        raise ValueError(
            "polynomial exponent matrix requires "
            f"{required_bytes} bytes, exceeding maximum_bytes={byte_limit}"
        )

    rows = np.zeros((term_count, n_dimensions), dtype=np.int64)
    cursor = 1
    for total_degree in range(1, degree + 1):
        # Stars-and-bars yields compositions of ``total_degree`` in lexicographic
        # order. Reversing each composition preserves the legacy graded order
        # without visiting the rejected Cartesian-product tuples.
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
    *,
    maximum_matrix_bytes: int = _DEFAULT_MAXIMUM_FEATURE_MATRIX_BYTES,
    working_memory_bytes: int = _DEFAULT_FEATURE_WORKING_BYTES,
) -> FloatArray:
    """Evaluate monomials described by exponent rows.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Sample-major input coordinates.
    exponents : ndarray of int, shape (n_terms, n_dimensions)
        Nonnegative power of each input variable in each monomial.
    maximum_matrix_bytes : int, default=536870912
        Maximum bytes occupied by the returned feature matrix.
    working_memory_bytes : int, default=16777216
        Approximate upper bound for each temporary power tile, excluding the
        returned feature matrix.

    Returns
    -------
    ndarray of shape (n_samples, n_terms)
        Monomial feature matrix.
    """
    x = _matrix(samples, "samples")
    raw_powers = np.asarray(exponents)
    try:
        numeric_powers = np.asarray(raw_powers, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "exponents must be a nonnegative integer matrix matching sample dimensions"
        ) from error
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
    matrix_limit = _positive_integer(maximum_matrix_bytes, "maximum_matrix_bytes")
    working_limit = _positive_integer(working_memory_bytes, "working_memory_bytes")
    float_bytes = np.dtype(np.float64).itemsize
    if working_limit < float_bytes:
        raise ValueError("working_memory_bytes must allow at least one float64 value")
    required_bytes = x.shape[0] * powers.shape[0] * float_bytes
    if required_bytes > matrix_limit:
        raise ValueError(
            "polynomial feature matrix requires "
            f"{required_bytes} bytes, exceeding maximum_matrix_bytes={matrix_limit}"
        )

    features = np.ones((x.shape[0], powers.shape[0]), dtype=np.float64)
    if features.size == 0:
        return features
    working_elements = max(working_limit // float_bytes, 1)
    term_chunk = min(powers.shape[0], max(isqrt(working_elements), 1))
    sample_chunk = min(x.shape[0], max(working_elements // term_chunk, 1))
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
    """Multi-output total-degree polynomial least-squares surrogate.

    Basis size, exponent storage, feature output, and temporary feature tiles
    have independent explicit limits. Increase a limit only after estimating
    the corresponding output and least-squares workload.
    """

    degree: int = 2
    maximum_terms: int = _DEFAULT_MAXIMUM_POLYNOMIAL_TERMS
    maximum_exponent_bytes: int = _DEFAULT_MAXIMUM_EXPONENT_BYTES
    maximum_feature_matrix_bytes: int = _DEFAULT_MAXIMUM_FEATURE_MATRIX_BYTES
    feature_working_memory_bytes: int = _DEFAULT_FEATURE_WORKING_BYTES
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    exponents: IntArray | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        _positive_integer(self.maximum_terms, "maximum_terms")
        _positive_integer(self.maximum_exponent_bytes, "maximum_exponent_bytes")
        _positive_integer(self.maximum_feature_matrix_bytes, "maximum_feature_matrix_bytes")
        working_bytes = _positive_integer(
            self.feature_working_memory_bytes,
            "feature_working_memory_bytes",
        )
        if working_bytes < np.dtype(np.float64).itemsize:
            raise ValueError("feature_working_memory_bytes must allow at least one float64 value")

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit total-degree polynomial coefficients by least squares.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses.

        Returns
        -------
        Self
            This fitted polynomial model.
        """
        x, y = _training_matrices(design_samples, measures)
        exponents = polynomial_exponents(
            x.shape[1],
            self.degree,
            maximum_terms=self.maximum_terms,
            maximum_bytes=self.maximum_exponent_bytes,
        )
        features = polynomial_features(
            x,
            exponents,
            maximum_matrix_bytes=self.maximum_feature_matrix_bytes,
            working_memory_bytes=self.feature_working_memory_bytes,
        )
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
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Evaluate the fitted polynomial at query designs.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major query designs.

        Returns
        -------
        Prediction
            Polynomial means of shape ``(n_samples, n_measures)`` without uncertainty.
        """
        if self.coefficients is None or self.exponents is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        features = polynomial_features(
            x,
            self.exponents,
            maximum_matrix_bytes=self.maximum_feature_matrix_bytes,
            working_memory_bytes=self.feature_working_memory_bytes,
        )
        return Prediction(features @ self.coefficients)


__all__ = ["PolynomialSurrogate", "polynomial_exponents", "polynomial_features"]
