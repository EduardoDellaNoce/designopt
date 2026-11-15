"""Protect the Gaussian-process `workers` option of the native binding: same results, checked input."""

from __future__ import annotations

import unittest
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from designoptrs import Surrogate

FloatArray = NDArray[np.float64]
Evidence: TypeAlias = "dict[str, Evidence] | list[Evidence] | float | int | str | bool | None"


def _evidence(value: object) -> Evidence:
    """Return fit evidence without elapsed times, with arrays as exact lists, for an equality check.

    The input is any nested diagnostics record of the binding: dictionaries, lists, arrays, and scalars.
    """
    if isinstance(value, dict):
        return {str(key): _evidence(item) for key, item in value.items() if key != "elapsed_seconds"}
    if isinstance(value, (list, tuple)):
        return [_evidence(item) for item in value]
    if isinstance(value, np.ndarray):
        return _evidence(value.tolist())
    if value is None or isinstance(value, (float, int, str, bool)):
        return value
    return repr(value)


def _fit(workers: int) -> tuple[Evidence, FloatArray, FloatArray]:
    """Fit the default family search with two optimizer starts, and predict a large query batch.

    Return the fit evidence, the means, and the deviations.
    """
    x = np.linspace(0.0, 1.0, 12)[:, None]
    model = Surrogate("gaussian-process", options={"optimizer_starts": 2, "retain_history": True, "workers": workers})
    model.fit(x, np.sin(4.0 * x) + x**2)
    prediction = model.predict(np.linspace(-0.1, 1.1, 12_000)[:, None])
    assert prediction.standard_deviation is not None
    return _evidence(model.diagnostics), prediction.mean, prediction.standard_deviation


class GaussianWorkerThreads(unittest.TestCase):
    """The worker count changes only the schedule of the native loops."""

    def test_three_workers_keep_the_fit_evidence_and_the_predictions(self) -> None:
        """workers=3 gives the same scores, counters, histories, means, and deviations as workers=1.

        Regression: a parallel family search, start search, or row split that changes any reported value.
        """
        serial = _fit(1)
        parallel = _fit(3)
        self.assertEqual(serial[0], parallel[0])
        np.testing.assert_array_equal(serial[1], parallel[1])
        np.testing.assert_array_equal(serial[2], parallel[2])

    def test_zero_workers_is_an_input_error(self) -> None:
        """workers=0 raises a ValueError that names the option, before any fit.

        Regression: a zero count that is accepted silently or that becomes a different count.
        """
        with self.assertRaisesRegex(ValueError, "workers must be positive"):
            Surrogate("gaussian-process", options={"workers": 0})


if __name__ == "__main__":
    unittest.main()
