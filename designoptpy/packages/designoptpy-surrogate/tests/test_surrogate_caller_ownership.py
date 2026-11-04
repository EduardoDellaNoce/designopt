# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that fitted surrogate state and learning results keep independent read-only arrays.

A fitted model copies its training data, so later caller edits cannot change its predictions.
Returned and stored arrays reject writes. Serialization converts object state into saved data;
pickle is Python's object serialization format. A restored model must keep the same protection.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from designoptpy.surrogate import ActiveLearningResult, GaussianProcessSurrogate, LinearSurrogate


def test_native_gp_training_and_prediction_exposure_is_read_only() -> None:
    """Verify that fitted training state and returned posterior arrays reject external writes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent caller writes or serialization from exposing mutable Gaussian-process
    training and posterior arrays.
    """
    designs = np.array([[0.0], [1.0], [2.0]])
    measures = np.array([0.0, 1.0, 4.0])
    model = GaussianProcessSurrogate(optimize_hyperparameters=False, standardize=False).fit(
        designs, measures
    )
    designs[:] = -1.0
    measures[:] = -1.0

    assert model.design_samples is not None and model.measures is not None
    np.testing.assert_allclose(model.design_samples[:, 0], [0.0, 1.0, 2.0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(model.measures[:, 0], [0.0, 1.0, 4.0], rtol=1e-14, atol=1e-14)
    assert not model.design_samples.flags.writeable
    assert not model.measures.flags.writeable
    with pytest.raises(ValueError):
        model.design_samples[0, 0] = 10.0

    prediction = model.predict(np.array([[0.5], [1.5]]))
    assert not prediction.mean.flags.writeable
    assert prediction.standard_deviation is not None
    assert not prediction.standard_deviation.flags.writeable

    restored_prediction = pickle.loads(pickle.dumps(prediction))
    assert not restored_prediction.mean.flags.writeable
    assert restored_prediction.standard_deviation is not None
    assert not restored_prediction.standard_deviation.flags.writeable

    restored_model = pickle.loads(pickle.dumps(model))
    assert restored_model.design_samples is not None
    assert restored_model.measures is not None
    assert not restored_model.design_samples.flags.writeable
    assert not restored_model.measures.flags.writeable
    np.testing.assert_allclose(restored_model.predict([[0.5]]).mean, prediction.mean[:1])


def test_active_learning_result_does_not_alias_caller_arrays() -> None:
    """Check that active-learning results copy caller designs and expose read-only arrays.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Changing the source after construction must leave the stored design unchanged.

    Regression: Prevent caller mutation or writable exposure from changing stored active-learning
    designs.
    """
    source = np.array([[1.0, 2.0]])
    result = ActiveLearningResult(LinearSurrogate(), source, source, ())
    source[:] = 9.0
    np.testing.assert_allclose(result.design_samples, [[1.0, 2.0]], rtol=1e-14, atol=1e-14)
    assert not result.design_samples.flags.writeable
    assert not result.measures.flags.writeable
