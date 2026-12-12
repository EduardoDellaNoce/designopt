# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Hold the support-vector regressor that leaves the global NumPy stream unchanged.

The module imports scikit-learn, so only :func:`designoptpy.surrogate.svm_regression_surrogate`
imports it, when it builds a model.
"""

from __future__ import annotations

import numpy as np
from sklearn.svm import SVR


class StreamNeutralSVR(SVR):  # type: ignore[misc]
    """Fit ``sklearn.svm.SVR`` and restore the legacy global NumPy stream afterward.

    ``SVR`` has no ``random_state`` option, so each fit draws one seed from ``numpy.random``.
    A regression fit does not use that seed, so the class restores the stream of the caller.
    The options and the fitted attributes are those of ``SVR``.
    """

    def fit(
        self,
        X: np.ndarray,  # noqa: N803 - scikit-learn names the design matrix X.
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> StreamNeutralSVR:
        """Fit the regressor; see ``sklearn.svm.SVR.fit``.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training designs.
        y : ndarray of shape (n_samples,)
            Training responses.
        sample_weight : ndarray of shape (n_samples,) or None, default=None
            Observation weights.

        Returns
        -------
        StreamNeutralSVR
            This fitted regressor.
        """
        stream = np.random.get_state()
        try:
            super().fit(X, y, sample_weight=sample_weight)
        finally:
            np.random.set_state(stream)
        return self
