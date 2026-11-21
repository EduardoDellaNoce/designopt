"""Protect native Bayesian optimization and its Python sampler, acquisition, optimizer, trainer, and stop protocols."""

from __future__ import annotations

from collections.abc import Generator
from typing import Literal
import unittest

import numpy as np

from designoptrs import BayesianSurrogate, ConstraintResiduals, DesignBox, bayesian_optimization
from designoptrs.contracts import (
    AcquisitionOptimizerOutput, BayesianConstraintTolerances, BayesianIteration, BayesianOptions,
    BayesianPrediction, FloatArray, UncertaintyKind,
)

SMALL: BayesianOptions = {"max_iterations": 3, "initial_evaluations": 4, "trial_batch_size": 3}


def parabola(point: FloatArray) -> float:
    """Return (x - 0.3)^2, minimal at x = 0.3."""
    return float((point[0] - 0.3) ** 2)


class MeanModel:
    """A caller model: the training mean everywhere, with unit standard deviation."""

    def __init__(self, values: FloatArray) -> None:
        """Keep the mean of the training responses."""
        self.level = float(np.mean(values))

    def predict(self, points: FloatArray, *, uncertainty_kind: UncertaintyKind = "response") -> BayesianPrediction:
        """Return the constant mean and unit deviation for each row."""
        rows = np.asarray(points).shape[0]
        return {"mean": np.full(rows, self.level), "standard_deviation": np.ones(rows), "uncertainty_kind": uncertainty_kind}


class BayesianOptimizationBehavior(unittest.TestCase):
    """Keep the native Bayesian solver and its collaborators reachable from Python."""

    def test_native_run_counts_every_observation_and_returns_native_models(self) -> None:
        """A default run returns its observations, its counts, and native models that predict.

        Regression: a record field, the model object, or the observation count is lost at the binding.
        """
        result = bayesian_optimization(parabola, DesignBox([0.0], [1.0]), options=SMALL, seed=2)
        self.assertEqual(result["counts"]["objective"], result["evaluated_objectives"].shape[0])
        selected = result["selected_observation_index"]
        self.assertIsNotNone(selected)
        self.assertEqual(result["objective_value"], float(np.min(result["evaluated_objectives"])))
        self.assertIs(result["feasible"], True)
        self.assertEqual(result["constraint_violation"], 0.0)
        model = result["surrogate"]
        self.assertIsInstance(model, BayesianSurrogate)
        assert isinstance(model, BayesianSurrogate)
        prediction = model.predict(np.array([[0.2], [0.8]]), uncertainty_kind="latent")
        self.assertEqual(prediction["mean"].shape, (2,))
        self.assertTrue(np.all(prediction["standard_deviation"] >= 0.0))
        self.assertEqual(prediction["uncertainty_kind"], "latent")
        self.assertEqual(result["history"][0]["acquisition_uncertainty_kind"], "latent")
        with self.assertRaisesRegex(ValueError, "unknown bayesian option: rng"):
            bayesian_optimization(parabola, DesignBox([0.0], [1.0]), options={"rng": 1})  # type: ignore[arg-type]

    def test_sampler_custom_acquisition_exploration_and_stop_reach_the_solver(self) -> None:
        """Each collaborator receives its documented arguments, and the stop callback ends the run.

        Regression: a collaborator that the binding drops, a custom acquisition without the model of
        the current fit, or a stop request that does not give status "stopped".
        """
        phases: list[str] = []
        models: list[object] = []
        updates: list[int] = []

        def sampler(lower: FloatArray, upper: FloatArray, count: int, seed: int, phase: str) -> FloatArray:
            """Return evenly spaced rows inside the box and record the phase."""
            phases.append(phase)
            return np.linspace(lower, upper, count + 2)[1:-1]

        def acquisition(points: FloatArray, model: object, current_best: float, exploration: float) -> FloatArray:
            """Return the predicted decrease below the incumbent, clipped at zero, and record the model."""
            models.append(model)
            assert isinstance(model, BayesianSurrogate)
            return np.maximum(current_best - model.predict(points)["mean"], 0.0)

        def exploration(initial: float, current: float, iteration: int) -> float:
            """Keep the offset constant and record the iteration."""
            updates.append(iteration)
            return current

        def stop(record: BayesianIteration) -> bool:
            """Stop after the second iteration."""
            return record["iteration"] >= 2

        result = bayesian_optimization(
            parabola, DesignBox([0.0], [1.0]), options=SMALL, sampling_function=sampler,
            acquisition_function=acquisition, exploration_update=exploration, stop_callback=stop,
        )
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["n_iterations"], 2)
        self.assertEqual(phases[0], "initial")
        self.assertIn("trial", phases)
        self.assertTrue(models)
        self.assertTrue(all(isinstance(model, BayesianSurrogate) for model in models))
        self.assertEqual(updates, [2])
        self.assertIsNone(result["history"][0]["acquisition_uncertainty_kind"])
        with self.assertRaisesRegex(ValueError, "bayesian_optimization requires finite model values"):
            bayesian_optimization(
                parabola, DesignBox([0.0], [1.0]), constraints=lambda x: ConstraintResiduals([x[0] - 0.9]),
                nonfinite_policy="reject",
            )

    def test_model_trainer_and_acquisition_optimizer_generator_reach_the_solver(self) -> None:
        """A caller model reaches the acquisition, and a generator optimizer exchanges counted requests.

        The optimizer asks one negative acquisition and one direct constraint query per start, then
        returns its start as the design. Regression: the trainer model is replaced by another object,
        the generator requests are not counted, or the output evidence does not reach the records.
        """
        trained: list[MeanModel] = []
        received: list[object] = []
        queries: list[int] = []

        def trainer(points: FloatArray, values: FloatArray, options: BayesianOptions) -> MeanModel:
            """Fit the mean model and record it."""
            self.assertEqual(options["trial_batch_size"], 3)
            trained.append(MeanModel(values))
            return trained[-1]

        def acquisition(points: FloatArray, model: object, current_best: float, exploration: float) -> FloatArray:
            """Return unit scores and record the model."""
            received.append(model)
            return np.ones(np.asarray(points).shape[0])

        def optimizer(
            start: FloatArray, bounds: DesignBox, tolerances: BayesianConstraintTolerances | None,
        ) -> Generator[FloatArray | tuple[Literal['constraints'], FloatArray], float | ConstraintResiduals, AcquisitionOptimizerOutput]:
            """Ask the negative acquisition and the residuals at the start, then return the start."""
            assert tolerances is not None
            value = yield start
            assert isinstance(value, float)
            residuals = yield ("constraints", start)
            assert isinstance(residuals, ConstraintResiduals)
            queries.append(1)
            return {"design": start, "negative_acquisition": value, "termination": "probe", "iterations": 0}

        result = bayesian_optimization(
            parabola, DesignBox([0.0], [1.0]), options=SMALL, seed=4,
            constraints=lambda x: ConstraintResiduals([x[0] - 0.95]), model_trainer=trainer,
            acquisition_function=acquisition, acquisition_optimizer=optimizer,
        )
        self.assertTrue(trained)
        self.assertTrue(received)
        self.assertTrue(all(any(model is fit for fit in trained) for model in received))
        self.assertIn(result["surrogate"], trained)
        outputs = [output for record in result["history"] for output in record["acquisition_optimizer_outputs"]]
        self.assertTrue(outputs)
        self.assertTrue(all(output["termination"] == "probe" for output in outputs))
        self.assertTrue(all(output["converged"] is None for output in outputs))
        observations = result["evaluated_objectives"].shape[0]
        self.assertEqual(result["counts"]["constraints"], observations + len(queries))
        with self.assertRaisesRegex(TypeError, "acquisition_optimizer must return a design vector"):
            bayesian_optimization(
                parabola, DesignBox([0.0], [1.0]), options=SMALL,
                acquisition_optimizer=lambda start, bounds, tolerances: "design",  # type: ignore[arg-type, return-value]
            )


if __name__ == "__main__":
    unittest.main()
