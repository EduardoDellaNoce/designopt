"""Protect the opt-in surrogate work-saving options of the native binding and their truthful evidence."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import DesignBox, Surrogate, SurrogateMapping, cross_validate, optimize_acquisition

FloatArray = NDArray[np.float64]


def _gaussian_process(covariance_callback_rows: int = 1) -> tuple[Surrogate, list[int]]:
    """Return a fitted fixed-family Gaussian process with a counted row-independent covariance callback."""
    calls: list[int] = []

    def covariance(left: FloatArray, right: FloatArray, scales: FloatArray) -> FloatArray:
        """Return a squared-exponential covariance and count the call."""
        calls.append(right.shape[0])
        distance = (left[:, None, :] - right[None, :, :]) / scales
        return np.exp(-0.5 * np.sum(distance**2, axis=2))

    model = Surrogate("gaussian-process", options={
        "kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": False,
        "covariance_callback_rows": covariance_callback_rows,
    }, covariance=covariance)
    x = np.linspace(0.0, 1.0, 6)[:, None]
    model.fit(x, np.hstack([np.sin(4.0 * x), np.cos(3.0 * x)]))
    calls.clear()
    return model, calls


class SurrogateWorkOptions(unittest.TestCase):
    """Each option is off by default and keeps the values that it promises to keep."""

    def test_mean_only_predictions_keep_means_and_skip_deviation_work(self) -> None:
        """uncertainty=False and mean_only=True return the ordinary means without deviations or prior calls."""
        model, calls = _gaussian_process()
        query = np.linspace(0.05, 0.95, 5)[:, None]
        full = model.predict(query)
        self.assertEqual(len(calls), 20)
        calls.clear()
        means = model.predict(query, uncertainty=False)
        self.assertIsNone(means.standard_deviation)
        np.testing.assert_array_equal(means.mean, full.mean)
        self.assertEqual(len(calls), 10)
        selected = model.predict(query, latent=True, outputs=[1])
        np.testing.assert_array_equal(selected.mean, full.mean[:, [1]])
        mapping = SurrogateMapping(performance_model=model, mean_only=True)
        response = mapping.response(query)
        np.testing.assert_array_equal(response.performance, full.mean)
        metadata = response.metadata
        assert metadata is not None
        output = metadata["performance_prediction_metadata"]
        assert output is not None
        self.assertIsNone(output.standard_deviation)
        with self.assertRaisesRegex(ValueError, "mean_only"):
            SurrogateMapping(performance_model=lambda rows: None, mean_only=True)  # type: ignore[arg-type, return-value]

    def test_blocked_covariance_callbacks_keep_predictions(self) -> None:
        """covariance_callback_rows=4 sends five rows in two cross calls and two prior calls with equal results."""
        query = np.linspace(0.05, 0.95, 5)[:, None]
        single, _ = _gaussian_process()
        blocked, calls = _gaussian_process(covariance_callback_rows=4)
        expected = single.predict(query)
        actual = blocked.predict(query)
        np.testing.assert_array_equal(actual.mean, expected.mean)
        assert actual.standard_deviation is not None and expected.standard_deviation is not None
        np.testing.assert_array_equal(actual.standard_deviation, expected.standard_deviation)
        self.assertEqual(calls, [4, 4, 1, 1] * 2)

    def test_cross_validation_without_the_all_rows_fit_returns_no_model(self) -> None:
        """refit_all_rows=False keeps the held-out predictions and metrics and saves one fit."""
        x = np.linspace(0.0, 1.0, 10)[:, None]
        y = 1.0 + 2.0 * x + 0.05 * np.sin(7.0 * x)
        refit = cross_validate(Surrogate(), x, y, options={"folds": 5})
        skipped = cross_validate(Surrogate(), x, y, options={"folds": 5, "refit_all_rows": False})
        self.assertIsNotNone(refit["model"])
        self.assertIsNone(skipped["model"])
        self.assertEqual(skipped["model_fits"], refit["model_fits"] - 1)
        np.testing.assert_array_equal(skipped["predictions"], refit["predictions"])

    def test_factory_search_interval_keeps_the_selection_between_searches(self) -> None:
        """search_interval=2 reuses the selected setting in the first append update and searches in the second."""
        x = np.linspace(0.0, 1.0, 12)[:, None]
        model = Surrogate("regression-factory", options={"trials": 3, "folds": 3, "search_interval": 2})
        model.fit(x, np.sin(3.0 * x))
        for update, reused in [(1, True), (2, False)]:
            new_x = np.array([[0.04 * update]])
            model.update(new_x, np.sin(3.0 * new_x))
            evidence = model.diagnostics
            assert evidence is not None and evidence["kind"] == "regression-factory"
            self.assertEqual(evidence["outputs"][0]["reused_selection"], reused)
            self.assertEqual(evidence["outputs"][0]["validation_fits"], 0 if reused else 9)

    def test_append_update_workflow_keeps_the_factory_search_interval(self) -> None:
        """An append-update learning workflow reaches the factory's own update and its search interval.

        Regression: the Python model adapters used the protocol's append-and-fit update, so every
        workflow update searched again although search_interval=2 asks to reuse the selection.
        """
        from designoptrs import train_learning_workflow

        model = Surrogate("regression-factory", options={"trials": 3, "folds": 3, "search_interval": 2})

        def evaluate(designs: FloatArray) -> FloatArray:
            """Return one smooth response column per design row."""
            return np.sin(3.0 * designs)

        result = train_learning_workflow(model, evaluate, DesignBox([0.0], [1.0]), initialization="designs",
                                         initial_designs=np.linspace(0.0, 1.0, 12)[:, None], strategy="distance",
                                         options={"run": {"iterations": 1}, "fit_policy": "append-update"},
                                         strategy_options={"candidate_count": 6}, seed=3)
        final = result["model"]
        assert final is not None
        evidence = final.diagnostics
        assert evidence is not None and evidence["kind"] == "regression-factory"
        self.assertTrue(evidence["outputs"][0]["reused_selection"])

    def test_acquisition_search_refines_only_the_best_starts(self) -> None:
        """refined_starts=1 searches the best start and reports the other start as not refined."""
        bounds = DesignBox([0.0], [1.0])
        result = optimize_acquisition(lambda rows: -(np.asarray(rows)[:, 0] - 0.7) ** 2, bounds, [[0.1], [0.6]],
                                      options={"refined_starts": 1})
        self.assertEqual(result["terminations"], ["not-refined", "step-tolerance"])
        np.testing.assert_array_equal(result["designs"][0], [0.1])
        self.assertTrue(result["converged"])


if __name__ == "__main__":
    unittest.main()
