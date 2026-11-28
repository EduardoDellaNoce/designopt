"""Protect native Bayesian optimization and its Python sampler, acquisition, optimizer, trainer, and stop protocols."""

from __future__ import annotations

from collections.abc import Generator
from typing import Literal
import unittest

import numpy as np

from designoptrs import (
    BayesianSurrogate, ConstraintResiduals, DesignBox, FeasibilityModel, bayesian_optimization, fit_bayesian_model,
)
from designoptrs.contracts import (
    AcquisitionOptimizerOutput, BayesianConstraintTolerances, BayesianFitContext, BayesianIteration, BayesianModel,
    BayesianOptimizationResult, BayesianOptions, BayesianPrediction, BayesianResponse, FloatArray, ModelTrainer,
    UncertaintyKind,
)

SMALL: BayesianOptions = {"max_iterations": 3, "initial_evaluations": 4, "trial_batch_size": 3}
MODELED: BayesianOptions = {"modeled_feasibility": True, "constraint_tolerance": 0.0, "initial_evaluations": 2,
                            "max_iterations": 4, "trial_batch_size": 4}


def bowl(point: FloatArray) -> float:
    """Return (x - 0.5)^2 + 0.03, minimal at the infeasible x = 0.5."""
    return float((point[0] - 0.5) ** 2 + 0.03)


def ring(point: FloatArray) -> ConstraintResiduals:
    """Return the inequality 0.04 - (x - 0.5)^2 <= 0: feasible at a distance of at least 0.2 from 0.5."""
    return ConstraintResiduals([0.04 - (point[0] - 0.5) ** 2])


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


class FeasibilityModelFailure(Exception):
    """The fixture exception of a caller model that fails after the run."""


class SwitchModel(MeanModel):
    """A mean model that raises FeasibilityModelFailure once its class switch is on."""

    failing = False

    def predict(self, points: FloatArray, *, uncertainty_kind: UncertaintyKind = "response") -> BayesianPrediction:
        """Return the mean prediction, or raise when the switch is on."""
        if SwitchModel.failing:
            raise FeasibilityModelFailure("caller model failed")
        return super().predict(points, uncertainty_kind=uncertainty_kind)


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

        def trainer(points: FloatArray, values: FloatArray, options: BayesianOptions,
                    context: BayesianFitContext) -> MeanModel:
            """Fit the mean model and record it; the fit context is unused."""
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

    def test_modeled_feasibility_records_its_score_kind_and_feasibility_models(self) -> None:
        """Modeled feasibility names the score of each record and keeps the models that computed it.

        Fixture: the bowl objective with the ring constraint, the two infeasible starts 0.45 and 0.55, zero
        tolerance, and four iterations. The first record seeks feasibility (kind "feasibility"), so its score is
        the probability of feasibility (PF) itself. In every record, `FeasibilityModel.probability` at the
        candidates gives exactly `predicted_feasibility`, so a frame can redraw the score of the search. Each
        iteration fits one objective and one constraint model. With a caller `model_trainer`, the record keeps
        the caller objects, and `probability` re-raises the original exception of a caller model after the run.
        Regression: the option key is unknown, a record field or the counters are lost at the binding, the models
        do not reproduce the stored PF, or an exception of a caller model becomes a generic RuntimeError.
        """
        result = bayesian_optimization(bowl, DesignBox([0.0], [1.0]), initial_design=[[0.45], [0.55]],
                                       options=MODELED, constraints=ring, seed=41)
        history = result["history"]
        self.assertEqual(len(history), result["n_iterations"])
        self.assertEqual(history[0]["acquisition_kind"], "feasibility")
        self.assertTrue({record["acquisition_kind"] for record in history} <= {"feasibility", "feasibility_weighted"})
        for record in history:
            feasibility = record["predicted_feasibility"]
            model = record["previous_feasibility_model"]
            assert feasibility is not None and model is not None
            self.assertIsInstance(model, FeasibilityModel)
            self.assertEqual(feasibility.shape, (record["candidate_points"].shape[0],))
            self.assertTrue(np.all((feasibility >= 0.0) & (feasibility <= 1.0)))
            np.testing.assert_array_equal(model.probability(record["candidate_points"]), feasibility)
            np.testing.assert_array_equal(model.tolerances, [0.0])
            self.assertIsInstance(model.inequality_models[0], BayesianSurrogate)
        np.testing.assert_array_equal(history[0]["predicted_improvement"], history[0]["predicted_feasibility"])
        self.assertEqual(result["model_fits"], 1 + 2 * result["n_iterations"])
        self.assertGreater(result["acquisition_rows"], 0)
        plain = bayesian_optimization(parabola, DesignBox([0.0], [1.0]), options=SMALL, seed=2)
        self.assertTrue(all(record["acquisition_kind"] == "acquisition" for record in plain["history"]))
        self.assertTrue(all(record["predicted_feasibility"] is None for record in plain["history"]))
        self.assertTrue(all(record["previous_feasibility_model"] is None for record in plain["history"]))

        trained: list[SwitchModel] = []

        def trainer(points: FloatArray, values: FloatArray, options: BayesianOptions,
                    context: BayesianFitContext) -> SwitchModel:
            """Fit the mean model, check the echoed options, and record the model; the fit context is unused."""
            self.assertIs(options["modeled_feasibility"], True)
            self.assertIsNone(options["max_model_fits"])
            trained.append(SwitchModel(values))
            return trained[-1]

        caller = bayesian_optimization(bowl, DesignBox([0.0], [1.0]), initial_design=[[0.45], [0.55]],
                                       options={**MODELED, "max_iterations": 1}, constraints=ring, seed=41,
                                       model_trainer=trainer)
        model = caller["history"][0]["previous_feasibility_model"]
        assert model is not None
        self.assertTrue(any(model.inequality_models[0] is fit for fit in trained))
        SwitchModel.failing = True
        try:
            with self.assertRaises(FeasibilityModelFailure):
                model.probability([[0.2]])
        finally:
            SwitchModel.failing = False
        with self.assertRaisesRegex(ValueError, "^modeled_feasibility requires inequality constraints$"):
            bayesian_optimization(bowl, DesignBox([0.0], [1.0]), options=MODELED)

    def test_surrogate_work_budgets_stop_with_their_own_statuses(self) -> None:
        """The model-fit and acquisition-row budgets stop a run with their own statuses and counters.

        Fixture: the modeled-feasibility run of the previous test. Three model fits allow the initial fit and one
        iteration, then `max_model_fits` stops the run. Five acquisition rows cannot finish the first search, so
        `max_acquisition_rows` stops it without a record. Neither status is a success or a useful completion.
        A zero budget is an input error.
        Regression: a budget key is unknown, a status is not reported or reads as another status, or a counter
        exceeds its budget.
        """
        fits = bayesian_optimization(bowl, DesignBox([0.0], [1.0]), initial_design=[[0.45], [0.55]],
                                     options={**MODELED, "max_model_fits": 3}, constraints=ring, seed=41)
        self.assertEqual(fits["status"], "max_model_fits")
        self.assertEqual(fits["model_fits"], 3)
        self.assertFalse(fits["success"])
        self.assertFalse(fits["useful_completion"])
        rows = bayesian_optimization(bowl, DesignBox([0.0], [1.0]), initial_design=[[0.45], [0.55]],
                                     options={**MODELED, "max_acquisition_rows": 5}, constraints=ring, seed=41)
        self.assertEqual(rows["status"], "max_acquisition_rows")
        self.assertLessEqual(rows["acquisition_rows"], 5)
        self.assertEqual(rows["n_iterations"], 0)
        self.assertEqual(rows["history"], [])
        self.assertFalse(rows["useful_completion"])
        with self.assertRaisesRegex(ValueError, "^max_model_fits must be positive when supplied$"):
            bayesian_optimization(parabola, DesignBox([0.0], [1.0]), options={"max_model_fits": 0})

    def test_trainer_that_calls_fit_bayesian_model_reproduces_the_builtin_warm_start(self) -> None:
        """A trainer that passes its previous model to fit_bayesian_model is the built-in warm-started fit.

        Fixture: the modeled-feasibility run (bowl objective, ring constraint, seed 41) with
        `warm_start_hyperparameters`, once with the native built-in fit and once with a trainer that returns
        `fit_bayesian_model(points, values, options, previous=context["previous"])`. Both runs evaluate the same
        rows, record the same scores, and fit models with the same `length_scale`, `signal_variance`, and `noise`.
        The trainer sees the responses in fit order as `{"kind", "column"}` records: the objective, then in each
        iteration the inequality column 0 and the objective refit. `previous` is None at the first fit of each
        response and afterwards the caller's own object of the previous fit of that response. A run without
        the warm start fits other length scales, so the fixture detects a lost warm start.
        Regression: the binding drops the fit context or the warm start, `previous` is a new object instead of
        the caller's object, or the public fit differs from the built-in fit.
        """
        warm_options: BayesianOptions = {**MODELED, "warm_start_hyperparameters": True}

        def run(options: BayesianOptions, model_trainer: ModelTrainer | None = None) -> BayesianOptimizationResult:
            """Run the modeled-feasibility fixture with the given options and trainer."""
            return bayesian_optimization(bowl, DesignBox([0.0], [1.0]), initial_design=[[0.45], [0.55]], options=options,
                                         constraints=ring, seed=41, model_trainer=model_trainer)

        calls: list[tuple[BayesianResponse, BayesianSurrogate | BayesianModel | None, BayesianSurrogate]] = []

        def trainer(points: FloatArray, values: FloatArray, options: BayesianOptions,
                    context: BayesianFitContext) -> BayesianSurrogate:
            """Run the public built-in fit with the previous model of the context, and record the call."""
            model = fit_bayesian_model(points, values, options, previous=context["previous"])
            calls.append((context["response"], context["previous"], model))
            return model

        built_in, trained, cold = run(warm_options), run(warm_options, trainer), run(MODELED)

        def fitted(result: BayesianOptimizationResult) -> list[tuple[float | None, float | None, float | None]]:
            """Return the fitted settings of the objective and inequality models of every record."""
            settings: list[tuple[float | None, float | None, float | None]] = []
            for record in result["history"]:
                feasibility = record["previous_feasibility_model"]
                assert feasibility is not None
                for model in [record["surrogate"], *feasibility.inequality_models]:
                    assert isinstance(model, BayesianSurrogate)
                    settings.append((model.length_scale, model.signal_variance, model.noise))
            return settings

        np.testing.assert_array_equal(trained["evaluated_points"], built_in["evaluated_points"])
        np.testing.assert_array_equal(trained["evaluated_objectives"], built_in["evaluated_objectives"])
        self.assertEqual(trained["model_fits"], built_in["model_fits"])
        self.assertEqual(len(trained["history"]), len(built_in["history"]))
        for trained_record, built_in_record in zip(trained["history"], built_in["history"]):
            np.testing.assert_array_equal(trained_record["predicted_improvement"], built_in_record["predicted_improvement"])
        self.assertEqual(fitted(trained), fitted(built_in))
        self.assertNotEqual(fitted(trained), fitted(cold))
        objective: BayesianResponse = {"kind": "objective", "column": None}
        inequality: BayesianResponse = {"kind": "inequality", "column": 0}
        self.assertEqual([response for response, _, _ in calls],
                         [objective] + [inequality, objective] * trained["n_iterations"])
        last: dict[str, BayesianSurrogate] = {}
        for response, previous, model in calls:
            self.assertIs(previous, last.get(response["kind"]))
            last[response["kind"]] = model

    def test_callable_acquisition_receives_warm_started_native_models(self) -> None:
        """A callable acquisition without model_trainer keeps the native fit and its warm start.

        Fixture: the parabola, the same seed, one iteration, and a callable acquisition that scores the latent
        mean below the incumbent, with and without `warm_start_hyperparameters`. The initial fit and iteration 1
        use the same model in both runs, so both runs evaluate the same rows. Only the refit after iteration 1
        differs: the warm start begins its likelihood search at the fitted values of the initial model, so the
        final model predicts other values on the same observations. The initial means compare exactly; the final
        means differ by more than 1e-9 (the fixture gives about 1e-6 on an objective range of about 0.28, far above
        rounding). The callable receives `BayesianSurrogate`
        objects with finite predictions, and every iteration counts one native fit.
        Regression: the call rejects the combination, the warm start is silently ignored, or the callable
        receives no working model.
        """
        grid = np.linspace(0.0, 1.0, 5).reshape(-1, 1)
        runs: dict[bool, BayesianOptimizationResult] = {}
        for warm in (False, True):
            received: list[object] = []

            def acquisition(points: FloatArray, model: object, current_best: float, exploration: float,
                            received: list[object] = received) -> FloatArray:
                """Return the latent mean decrease below the incumbent plus a small deviation bonus."""
                received.append(model)
                assert isinstance(model, BayesianSurrogate)
                prediction = model.predict(points, uncertainty_kind="latent")
                return np.maximum(current_best - prediction["mean"], 0.0) + 0.01 * prediction["standard_deviation"]

            result = bayesian_optimization(parabola, DesignBox([0.0], [1.0]), seed=2, acquisition_function=acquisition,
                                           options={**SMALL, "max_iterations": 1, "warm_start_hyperparameters": warm})
            self.assertTrue(received)
            self.assertTrue(all(isinstance(model, BayesianSurrogate) for model in received))
            self.assertEqual(result["model_fits"], 1 + result["n_iterations"])
            runs[warm] = result
        cold, warm_run = runs[False], runs[True]
        self.assertEqual(warm_run["n_iterations"], 1)
        np.testing.assert_array_equal(warm_run["evaluated_points"], cold["evaluated_points"])
        cold_initial, warm_initial = cold["initial_surrogate"], warm_run["initial_surrogate"]
        cold_final, warm_final = cold["surrogate"], warm_run["surrogate"]
        assert isinstance(cold_initial, BayesianSurrogate) and isinstance(warm_initial, BayesianSurrogate)
        assert isinstance(cold_final, BayesianSurrogate) and isinstance(warm_final, BayesianSurrogate)
        np.testing.assert_array_equal(warm_initial.predict(grid)["mean"], cold_initial.predict(grid)["mean"])
        warm_mean = warm_final.predict(grid)["mean"]
        self.assertTrue(np.all(np.isfinite(warm_mean)))
        self.assertGreater(float(np.max(np.abs(warm_mean - cold_final.predict(grid)["mean"]))), 1e-9)


if __name__ == "__main__":
    unittest.main()
