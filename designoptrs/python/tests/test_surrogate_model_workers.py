"""Protect the opt-in native worker counts of surrogate models: three workers keep the one-worker results."""

from __future__ import annotations

import unittest

import numpy as np

from designoptrs import Classifier, Surrogate
from designoptrs.contracts import (
    EnsembleTreeOptions, RegressionFactoryOptions, StepwiseLinearOptions, SurrogateFitDiagnostics, SurrogateKind,
)


def _comparable(evidence: SurrogateFitDiagnostics | None) -> dict[str, object]:
    """Return model evidence without its elapsed time, which differs between any two fits."""
    assert evidence is not None
    return {key: value for key, value in evidence.items() if key != "elapsed_seconds"}


class NativeModelWorkers(unittest.TestCase):
    """Each `workers` option is off by default and keeps every value, count, and selection of one worker."""

    def test_surrogate_workers_keep_predictions_and_evidence(self) -> None:
        """Factory, forest, and stepwise fits on three workers return the one-worker predictions and evidence."""
        rows = np.arange(24.0)
        x = np.column_stack([rows / 23.0, np.sin(rows), np.cos(2.0 * rows)])
        y = np.column_stack([1.0 + 2.0 * x[:, 0] - x[:, 1] + 3.0 * x[:, 0] * x[:, 2], np.sin(3.0 * x[:, 0])])
        cases: list[tuple[SurrogateKind, RegressionFactoryOptions | EnsembleTreeOptions | StepwiseLinearOptions]] = [
            ("regression-factory", {"trials": 4, "folds": 3, "retain_history": True}),
            ("ensemble-tree", {"trees": 8, "seed": 2}),
            ("ensemble-tree", {"trees": 8, "streams": "per-tree", "tree": {"maximum_features": 2}}),
            ("stepwise-linear", {"retain_history": True}),
        ]
        for kind, options in cases:
            serial = Surrogate(kind, options=options)
            parallel_options = options.copy()
            parallel_options["workers"] = 3
            parallel = Surrogate(kind, options=parallel_options)
            serial.fit(x, y)
            parallel.fit(x, y)
            np.testing.assert_array_equal(parallel.predict(x).mean, serial.predict(x).mean)
            self.assertEqual(_comparable(parallel.diagnostics), _comparable(serial.diagnostics), kind)
        with self.assertRaisesRegex(ValueError, "workers"):
            Surrogate("stepwise-linear", options={"workers": 0})
        ordered = Surrogate("ensemble-tree", options={"workers": 3, "tree": {"maximum_features": 2}})
        with self.assertRaisesRegex(ValueError, "per"):
            ordered.fit(x, y)

    def test_svm_search_workers_keep_the_selected_pair(self) -> None:
        """An SVM search on three workers selects the one-worker pair with the same counts and margins."""
        t = np.linspace(0.0, 1.0, 30)
        x = np.column_stack([t, np.sin(7.0 * t)])
        labels = (t > 0.3) & (t < 0.7)
        labels[[3, 20]] = ~labels[[3, 20]]
        fitted = []
        for workers in (1, 3):
            model = Classifier("svm", options={"hyperparameter_trials": 8, "search_seed": 1, "workers": workers})
            model.fit(x, labels)
            fitted.append(model)
        serial, parallel = fitted
        self.assertEqual(parallel.diagnostics, serial.diagnostics)
        np.testing.assert_array_equal(parallel.classify(x)["decision"], serial.classify(x)["decision"])


if __name__ == "__main__":
    unittest.main()
