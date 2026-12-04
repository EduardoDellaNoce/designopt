# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Linear least-squares surrogate with one coefficient column per output.

The model predicts each output as an affine function of the design coordinates: a constant
intercept plus one coefficient per coordinate. Without the intercept, the map is linear and
sends a zero design to a zero response. Least squares minimizes the sum of squared residuals
``r = y - X @ b``, where the design matrix ``X`` holds one row per training design. When ``X``
is rank deficient, the fit returns the minimum-norm solution of :func:`numpy.linalg.lstsq`.

Weights. A weighted fit minimizes ``r.T @ W @ r`` for each output. Vector weights form a
diagonal ``W``. A weight matrix must be positive semidefinite: ``r.T @ W @ r >= 0`` for every
residual ``r``, so no residual direction lowers the error. The fit multiplies ``X`` and ``y``
by a factor ``R = sqrt(diag(eigenvalues)) @ eigenvectors.T`` with ``R.T @ R = W``, and then
solves ordinary least squares. A common positive factor of the weights does not change the
solution, so the fit rescales them first: vector weights to a mean positive weight of 1, and
a matrix to a largest magnitude of 1.

A weight matrix passes two tolerance checks after this rescaling:

- Symmetry: ``||W - W.T||_F <= 1e-12 * max(1, ||W||_F)`` (Frobenius norms). The fit then
  uses the symmetric part ``(W + W.T) / 2``. Nothing is lost, because ``r.T @ W @ r``
  depends only on the symmetric part.
- Definiteness: no eigenvalue is below ``-n * eps * max|lambda|``, with ``n`` retained rows
  and the float64 machine epsilon ``eps``. This is the rank tolerance of
  :func:`numpy.linalg.matrix_rank`, of the order of the eigensolver rounding error. A more
  negative eigenvalue is a genuine negative weight direction. Accepted negative eigenvalues
  are set to zero. Positive eigenvalues are kept.

The vector path rejects every negative weight, so both paths reject genuine negative weights.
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
    """Ordinary or weighted linear least-squares model of several outputs.

    The module docstring gives the fit and the weight rules.

    Parameters
    ----------
    include_intercept : bool, default=True
        True adds a constant column to the design matrix. A change takes effect at the next
        fit.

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
        """Fit the coefficients of every output to the finite training rows.

        Rows with a NaN or infinite design or measure value are removed. A failed fit
        leaves the model unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs, one row per sample.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Responses paired with the training designs. A vector is one output.
        sample_weight : ndarray or None, default=None
            Nonnegative row weights of shape ``(n_samples,)``, with a positive weight on a
            retained row, or a symmetric positive-semidefinite matrix of shape
            ``(n_samples, n_samples)``. Every supplied weight must be finite, also on removed
            rows. None gives an ordinary fit.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If the inputs are not real, the shapes disagree, or no row is finite. If the
            weights are not finite, have the wrong shape or rank, are negative or zero on
            every retained row, or form a matrix that is asymmetric, not positive
            semidefinite, or zero after the tolerance checks.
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
        """Append rows to the accepted training data and refit.

        The combined data are the accepted training rows followed by the new rows as passed.
        :meth:`fit` then removes the new rows with NaN or infinite values. On an unfitted
        model, the call equals :meth:`fit` on the new rows.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs, one row per sample.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses.
        sample_weight : ndarray or None, default=None
            Weights of the combined rows, in their order, passed to :meth:`fit`.

        Returns
        -------
        Self
            This model.

        Raises
        ------
        ValueError
            If the new arrays are not real or not paired sample-major matrices. If no new
            row is finite in every column, the widths differ from the fitted data, or
            :meth:`fit` rejects the combined data.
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
        """Number of design columns used as predictors, without the intercept.

        Returns
        -------
        int or None
            ``n_dimensions`` of the fitted data. None before fitting.
        """
        return None if self.design_samples is None else self.design_samples.shape[1]

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict the outputs at query designs.

        The query matrix gets the intercept column of the last fit.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.

        Returns
        -------
        Prediction
            Mean of shape ``(n_samples, n_measures)``, without uncertainty.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries are not finite or their width differs from the fitted width. If
            the product overflows float64 (``"prediction mean is not finite: ..."``). This
            error is the only overflow signal: NumPy does not warn.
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
