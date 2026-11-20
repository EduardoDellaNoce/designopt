# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit and query linear least-squares response models.

The module fits one coefficient matrix to paired design and response rows, with optional
weights.
Prediction multiplies the design basis by the fitted coefficients.
This module depends on core arrays and shared prediction and training interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.surrogate.model_protocols import (
    Prediction,
    _matrix,
    _real_numeric_array,
    _training_matrices,
    _training_row_record,
)


@dataclass(slots=True)
class LinearSurrogate:
    """Fit ordinary or weighted linear least-squares models to multiple outputs.

    Parameters
    ----------
    include_intercept : bool, default=True
        True adds a constant column to the design matrix.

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
    coefficients : ndarray or None
        Fitted coefficient matrix of shape ``(n_terms, n_measures)``. With an
        intercept, row 0 holds the constant terms and ``n_terms = n_dimensions + 1``.
        None before fitting.

    Notes
    -----
    Least squares minimizes squared differences between predicted and observed
    responses. An intercept adds a constant term; each other coefficient multiplies one
    design coordinate. A weighted sum plus a constant is an affine map. Without the
    intercept, the map is linear and sends a zero input to a zero response.
    """

    include_intercept: bool = True
    _fitted_include_intercept: bool = field(default=True, init=False, repr=False)
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
    coefficients: FloatArray | None = field(default=None, init=False)

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Fit an ordinary or weighted multi-output linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs. Rows with NaN or
            infinite data are removed.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses paired with the training designs.
        sample_weight : ndarray, optional
            Nonnegative row weights of shape ``(n_samples,)`` or a symmetric
            positive-semidefinite matrix of shape ``(n_samples, n_samples)``.
            Every supplied weight must be finite, including discarded rows.

        Returns
        -------
        Self
            This instance with fitted coefficients and filtered training data.

        Raises
        ------
        ValueError
            If shapes disagree or the supplied weights are invalid.

        Notes
        -----
        The method builds the linear design matrix with the configured intercept. It
        applies observation or matrix weights, then solves least squares for all output
        coefficients. Vector weights are rescaled so the mean positive weight is 1, and
        matrix weights are divided by their largest magnitude. A common positive factor
        does not change the weighted least-squares solution.

        A weight matrix ``W`` enters through a factor
        ``R = sqrt(diag(eigenvalues)) @ eigenvectors.T`` with ``R^T R = W``. The fit
        therefore minimizes ``r^T W r`` for each output residual ``r``. When the weighted
        design matrix is rank deficient, :func:`numpy.linalg.lstsq` returns the
        minimum-norm solution.

        Matrix weights pass two tolerance checks after the division by the largest
        magnitude. The symmetry check accepts ``||W - W^T||_F <= 1e-12 * max(1, ||W||_F)``
        (Frobenius norms). The fit then uses the symmetric part ``(W + W^T) / 2``. This
        loses nothing, because ``r^T W r`` equals ``r^T ((W + W^T) / 2) r`` for every
        residual ``r``. The definiteness check rejects an eigenvalue below
        ``-n * eps * max|lambda|``, where ``n`` is the retained row count and ``eps`` is
        the float64 machine epsilon. This tolerance is the standard rank tolerance of
        :func:`numpy.linalg.matrix_rank`. It is of the order of the eigensolver
        roundoff, so a larger negative eigenvalue is a genuine negative weight direction.
        Eigenvalues inside the tolerance are set to zero. The vector path rejects every
        negative weight, so both paths reject genuine negative weights.

        The intercept is the constant response term. Least squares minimizes squared
        differences between predictions and observations.
        A residual is a prediction minus its observed response in this fit. A
        positive-semidefinite weight matrix gives nonnegative weighted squared error for
        every residual vector. This property is positive semidefiniteness.
        """
        raw_x = _real_numeric_array(design_samples, "design_samples")
        raw_y = _real_numeric_array(measures, "measures")
        if raw_y.ndim == 1:
            raw_y = raw_y[:, None]
        if raw_x.ndim != 2 or raw_y.ndim != 2 or raw_x.shape[0] != raw_y.shape[0]:
            raise ValueError("training data must be sample-major matrices with matching rows")
        valid = np.all(np.isfinite(raw_x), axis=1) & np.all(np.isfinite(raw_y), axis=1)
        x, y = raw_x[valid], raw_y[valid]
        if x.shape[0] == 0:
            raise ValueError("no finite training samples are available")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self.include_intercept else x
        if sample_weight is not None:
            weights = _real_numeric_array(sample_weight, "sample_weight")
            if np.any(~np.isfinite(weights)):
                raise ValueError("sample_weight must be finite for every supplied observation")
            if weights.ndim == 1:
                if weights.shape != (raw_x.shape[0],):
                    raise ValueError("sample_weight vector must match the original sample count")
                if np.any(weights < 0):
                    raise ValueError("sample_weight must be nonnegative")
                weights = weights[valid]
                if np.any(~np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
                    raise ValueError(
                        "sample_weight must be finite, nonnegative, and contain a positive entry"
                    )
                weights = weights / np.max(weights)
                root_weights = np.sqrt(weights / np.mean(weights[weights > 0]))
                design = design * root_weights[:, None]
                target = y * root_weights[:, None]
            elif weights.ndim == 2:
                if weights.shape != (raw_x.shape[0], raw_x.shape[0]):
                    raise ValueError("sample_weight matrix must be square with one row per sample")
                weights = weights[np.ix_(valid, valid)]
                if np.any(~np.isfinite(weights)):
                    raise ValueError("sample_weight matrix must be finite and symmetric")
                magnitude = np.max(np.abs(weights))
                if magnitude == 0.0:
                    raise ValueError("sample_weight matrix must be nonzero")
                weights = weights / magnitude
                # The quadratic form r^T W r depends only on the symmetric part of W.
                # Accept roundoff asymmetry relative to the Frobenius norm, then fit
                # that symmetric part, so both triangles of W enter the fit.
                asymmetry = np.linalg.norm(weights - weights.T)
                if asymmetry > 1e-12 * max(1.0, float(np.linalg.norm(weights))):
                    raise ValueError("sample_weight matrix must be symmetric")
                weights = 0.5 * (weights + weights.T)
                eigenvalues, eigenvectors = np.linalg.eigh(weights)
                tolerance = (
                    np.finfo(float).eps
                    * max(weights.shape[0], 1)
                    * float(np.max(np.abs(eigenvalues)))
                )
                if np.any(eigenvalues < -tolerance) or not np.any(eigenvalues > tolerance):
                    raise ValueError(
                        "sample_weight matrix must be positive semidefinite and nonzero"
                    )
                root_matrix = np.sqrt(np.maximum(eigenvalues, 0.0))[:, None] * eigenvectors.T
                design = root_matrix @ design
                target = root_matrix @ y
            else:
                raise ValueError("sample_weight must be a vector or square matrix")
        else:
            target = y
        self.coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        self._fitted_include_intercept = self.include_intercept
        self.design_samples = x.copy()
        self.measures = y.copy()
        self.accepted_rows, self.discarded_rows = _training_row_record(valid)
        return self

    def update(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Append observations and refit the weighted linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New output observations.
        sample_weight : ndarray, optional
            Weights passed to :meth:`fit` for the combined data set.

        Returns
        -------
        Self
            This refitted model.

        Raises
        ------
        ValueError
            If shapes disagree, no new row is finite in every column, or the weights
            are invalid.

        Notes
        -----
        The combined data keep the new rows as supplied, so the weights stay aligned
        with them. :meth:`fit` then removes rows with NaN or infinite values.
        """
        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures")
        if y.ndim == 1:
            y = y[:, None]
        # Apply the shared training-row rule to the new batch: an update must add a finite row.
        _training_matrices(x, y)
        if self.design_samples is not None and self.measures is not None:
            if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
                raise ValueError("new data dimensions must match the fitted data")
            x = np.vstack((self.design_samples, x))
            y = np.vstack((self.measures, y))
        return self.fit(x, y, sample_weight=sample_weight)

    @property
    def n_predictors(self) -> int | None:
        """Return the fitted linear predictor count, excluding the intercept.

        No call-time inputs.

        Returns
        -------
        int or None
            Number of design columns used as predictors, a nonnegative integer equal to
            ``n_dimensions``. None before fitting.

        Notes
        -----
        The intercept is the constant response term; it does not count as an input
        predictor.
        """
        return None if self.design_samples is None else self.design_samples.shape[1]

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict outputs from the fitted linear coefficients.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs matching the fitted design width.

        Returns
        -------
        Prediction
            Mean array of shape ``(n_samples, n_measures)`` without uncertainty.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries are not finite. If their width differs from the fitted width.
            If the product overflows float64 (``"prediction mean is not finite: ..."``).

        Notes
        -----
        The method multiplies the query design matrix, including any fitted intercept
        column, by the fitted coefficient matrix. Linear predictions do not supply
        uncertainty. The NumPy overflow warning of the product is suppressed, so the owned
        error of :class:`Prediction` is the only overflow signal.
        """
        if self.coefficients is None or self.design_samples is None:
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        design = np.column_stack((np.ones(x.shape[0]), x)) if self._fitted_include_intercept else x
        # Prediction raises the owned nonfinite-mean error when the product overflows.
        with np.errstate(over="ignore", invalid="ignore"):
            mean = design @ self.coefficients
        return Prediction(mean)


__all__ = ["LinearSurrogate"]
