"""Test public import routes through observable model behavior.

Fit a linear model through each supported import route and select output columns.
This checks usable predictions without asserting implementation structure.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from types import ModuleType

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt import surrogate
from designopt.surrogate import models


@pytest.mark.parametrize("api", [surrogate, models])
def test_public_linear_model_fits_and_selects_outputs(api: ModuleType) -> None:
    """Verify both public import routes provide fitted multi-output predictions."""
    model = api.LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    prediction = api.select_prediction(model.predict(np.array([[3.0]])), 1)
    assert_allclose(prediction.mean, [[0.0]], atol=1e-12)
