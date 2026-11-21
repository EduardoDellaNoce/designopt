"""Protect native custom Gaussian covariance, trend, ownership, and original callback failures."""

from __future__ import annotations

import unittest
from collections.abc import Generator
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptrs import CallbackSurrogate, DesignBox, Prediction, Surrogate, cross_validate, select_model, train_active
from designoptrs.contracts import (
    GaussianBuiltinCovarianceProvenance, GaussianBuiltinTrendProvenance, GaussianCallbackComponentProvenance,
    GaussianCallbackOptimizerProvenance, GaussianProcessFitDiagnostics, GaussianProcessOptions,
)

FloatArray = NDArray[np.float64]


class CustomGaussianWorkflows(unittest.TestCase):
    """Keep callback priors and Python exception identity through native fitting and prediction."""

    def test_covariance_optimizer_generator_copies_controls_and_keeps_actual_work_separate(self) -> None:
        """Native likelihood queries remain synchronous, with copied controls and absent reported work preserved.

        Regression (typed record): `GaussianCallbackOptimizerProvenance` names another key than the
        runtime key `native-callback`.
        """
        from designoptrs import with_gaussian_covariance_optimizer
        from designoptrs.contracts import (
            GaussianCovarianceGradientEvaluation, GaussianCovarianceGradientQuery,
            GaussianCovarianceProblem, GaussianCovarianceSolution,
        )

        retained: list[FloatArray] = []

        def optimizer(problem: GaussianCovarianceProblem) -> Generator[
            ArrayLike | GaussianCovarianceGradientQuery,
            float | GaussianCovarianceGradientEvaluation, GaussianCovarianceSolution,
        ]:
            """Probe each native start once, then report that same unconstrained logarithmic vector."""
            initial = problem["initial"].copy()
            retained.append(problem["initial"])
            self.assertGreater(problem["noise_standard_deviation_lower_bound"], 0.0)
            self.assertTrue(problem["analytic_gradient"])
            problem["initial"][:] = 99.0
            objective = yield initial.copy()
            assert isinstance(objective, float)
            self.assertTrue(np.isfinite(objective))
            return {"status": "converged", "log_parameters": initial}

        template = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "basis": "zero", "standardize": False,
                             "length_scales": [0.5], "noise_standard_deviation": float(np.sqrt(0.1)), "optimizer_starts": 2,
                             "maximum_search_iterations": 2, "fit_failure_action": "error"})
        model = with_gaussian_covariance_optimizer(template, optimizer, name="fixture")
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        self.assertIsNone(template.training_data)
        diagnostics = model.diagnostics
        assert diagnostics is not None and diagnostics["kind"] == "gaussian-process"
        output = diagnostics["outputs"][0]
        evidence = output["covariance_optimizer"]
        assert evidence is not None
        self.assertEqual(output["search_termination"], "optimizer-converged")
        self.assertIsNone(output["primary_search_termination"])
        self.assertEqual(evidence["actual_optimizer_calls"], 2)
        self.assertEqual(evidence["actual_objective_calls"], 2)
        self.assertEqual(evidence["validated_candidates"], 2)
        for trial in evidence["trials"]:
            self.assertEqual(trial["actual_objective_calls"], 1)
            self.assertIsNone(trial["solution"]["reported_objective_calls"])
            self.assertIsNone(trial["solution"]["iterations"])
            self.assertIsNotNone(trial["recomputed_objective"])
        before = model.predict([[0.5]]).mean
        for array in retained:
            array[:] = -999.0
        np.testing.assert_allclose(model.predict([[0.5]]).mean, before)
        provenance = model.provenance
        assert provenance is not None
        self.assertEqual(provenance["configured"]["covariance_optimizer"], {"native-callback": {"name": "fixture"}})
        self.assertEqual(GaussianCallbackOptimizerProvenance.__required_keys__, frozenset({"native-callback"}))
        restored = with_gaussian_covariance_optimizer(model)
        np.testing.assert_allclose(restored.predict([[0.5]]).mean, before)

    def test_covariance_optimizer_failures_preserve_python_identity_and_previous_fit(self) -> None:
        """Provider failures bypass reduced fitting fallback, and Boolean report counts remain invalid."""
        from designoptrs import with_gaussian_covariance_optimizer
        from designoptrs.contracts import GaussianCovarianceProblem, GaussianCovarianceSolution

        failure = LookupError("original covariance optimizer failure")
        mode = ["valid"]

        def optimizer(problem: GaussianCovarianceProblem) -> GaussianCovarianceSolution:
            """Return one native start or raise the original provider error before native candidate acceptance."""
            if mode[0] == "error":
                raise failure
            return {"status": "converged", "log_parameters": problem["initial"],
                    "iterations": cast(int, True) if mode[0] == "boolean" else None}

        template = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "basis": "zero", "optimizer_starts": 1})
        model = with_gaussian_covariance_optimizer(template, optimizer)
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        before = model.predict([[0.5]]).mean
        mode[0] = "error"
        try:
            model.fit([[0.0], [2.0]], [[0.0], [2.0]])
        except LookupError as raised:
            self.assertIs(raised, failure)
            names: list[str] = []
            traceback = raised.__traceback__
            while traceback is not None:
                names.append(traceback.tb_frame.f_code.co_name)
                traceback = traceback.tb_next
            self.assertIn("optimizer", names)
        else:
            self.fail("Gaussian optimizer did not preserve its original Python error")
        np.testing.assert_allclose(model.predict([[0.5]]).mean, before)
        mode[0] = "boolean"
        with self.assertRaises(TypeError):
            model.fit([[0.0], [2.0]], [[0.0], [2.0]])
        np.testing.assert_allclose(model.predict([[0.5]]).mean, before)

    def test_custom_nonstationary_prior_and_callback_inputs_are_owned(self) -> None:
        """A far query uses its custom covariance diagonal; callback mutation cannot alter native input arrays."""
        retained: list[FloatArray] = []

        def covariance(left: FloatArray, right: FloatArray, scales: FloatArray) -> FloatArray:
            """Return a nonstationary positive-semidefinite covariance, then mutate only copied arguments."""
            distance = (left[:, None, :] - right[None, :, :]) / scales
            correlation = np.exp(-0.5 * np.sum(distance**2, axis=2))
            result = np.sqrt(4.0 + left[:, 0] ** 2)[:, None] * correlation
            result *= np.sqrt(4.0 + right[:, 0] ** 2)[None, :]
            retained.extend((left, right, scales))
            left[:] = 99.0
            right[:] = 99.0
            scales[:] = 99.0
            return result

        samples = np.array([[0.0], [1.0]])
        model = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "basis": "zero", "standardize": False,
                          "length_scales": [0.25], "noise_standard_deviation": float(np.sqrt(0.1)), "optimize_hyperparameters": False,
                          "fit_failure_action": "error"}, covariance=covariance)
        self.assertIsNone(model.diagnostics)
        model.fit(samples, [[0.0], [1.0]])
        np.testing.assert_array_equal(samples, [[0.0], [1.0]])
        latent = model.predict([[20.0]], latent=True)
        response = model.predict([[20.0]])
        assert latent.standard_deviation is not None and response.standard_deviation is not None
        np.testing.assert_allclose(latent.standard_deviation**2, [[404.0]], atol=1e-8)
        np.testing.assert_allclose(response.standard_deviation**2, [[404.1]], atol=1e-8)
        self.assertEqual(latent.uncertainty_kind, "latent")
        provenance = model.provenance
        assert provenance is not None and provenance["fitted"] is not None
        self.assertFalse(provenance["fitted"][0]["callbacks_serializable"])
        training = model.training_data
        assert training is not None
        np.testing.assert_array_equal(training["samples"], samples)
        for array in retained:
            array[:] = -7.0
        np.testing.assert_allclose(model.predict([[20.0]], latent=True).mean, latent.mean)

    def test_covariance_failure_keeps_exception_identity_traceback_and_previous_fit(self) -> None:
        """Callback evaluation failures bypass numerical fallback and leave the previous successful fit usable."""
        failure = LookupError("original covariance failure")
        fail = [False]

        def covariance(left: FloatArray, right: FloatArray, scales: FloatArray) -> FloatArray:
            """Raise one stable Python exception or return squared-exponential covariance."""
            if fail[0]:
                raise failure
            distance = (left[:, None, :] - right[None, :, :]) / scales
            return np.exp(-0.5 * np.sum(distance**2, axis=2))

        model = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": False}, covariance=covariance)
        model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        before = model.predict([[0.5]]).mean
        for operation in ("fit", "predict"):
            fail[0] = True
            with self.subTest(operation=operation):
                try:
                    if operation == "fit":
                        model.fit([[0.0], [2.0]], [[0.0], [2.0]])
                    else:
                        model.predict([[0.5]])
                except LookupError as raised:
                    self.assertIs(raised, failure)
                    traceback = raised.__traceback__
                    names: list[str] = []
                    while traceback is not None:
                        names.append(traceback.tb_frame.f_code.co_name)
                        traceback = traceback.tb_next
                    self.assertIn("covariance", names)
                else:
                    self.fail("native custom covariance did not restore the original Python failure")
            fail[0] = False
            np.testing.assert_allclose(model.predict([[0.5]]).mean, before)

    def test_custom_trend_preserves_basis_and_prediction_errors(self) -> None:
        """A custom affine trend predicts its represented response and preserves a later Python prediction error."""
        fail = [False]
        failure = ArithmeticError("original trend failure")

        def trend(samples: FloatArray) -> FloatArray:
            """Return intercept and coordinate basis columns from owned finite designs."""
            if fail[0]:
                raise failure
            result = np.column_stack((np.ones(samples.shape[0]), samples[:, 0]))
            samples[:] = 123.0
            return result

        model = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": False,
                          "standardize": False, "fit_failure_action": "error"}, trend=trend)
        model.fit([[0.0], [1.0], [2.0]], [[1.0], [3.0], [5.0]])
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[7.0]], atol=1e-10)
        fail[0] = True
        with self.assertRaises(ArithmeticError) as raised:
            model.predict([[3.0]])
        self.assertIs(raised.exception, failure)
        fail[0] = False
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[7.0]], atol=1e-10)

    def test_custom_callback_outputs_and_scalar_controls_reject_complex_coercion(self) -> None:
        """Complex covariance arrays and Boolean integer controls cannot become real model evidence."""
        def covariance(left: FloatArray, right: FloatArray, scales: FloatArray) -> NDArray[np.complex128]:
            """Return an invalid complex covariance to exercise the copied-array boundary."""
            return np.ones((left.shape[0], right.shape[0]), dtype=np.complex128)

        model = Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": False}, covariance=covariance)
        with self.assertRaises(TypeError):
            model.fit([[0.0], [1.0]], [[0.0], [1.0]])
        with self.assertRaises(TypeError):
            Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "optimizer_starts": cast(int, True)})
        with self.assertRaises(TypeError):
            Surrogate("gaussian-process", options={"kernel_candidates": None, "basis_candidates": None, "noise_standard_deviation": cast(float, np.complex128(1.0 + 2.0j))})
        with self.assertRaises(ValueError):
            Surrogate("gaussian-process", options=cast(GaussianProcessOptions, {"unknown": 1.0}))

    def test_nonlinear_response_and_jacobian_keep_owned_inputs_and_original_failures(self) -> None:
        """Native nonlinear least squares uses copied response/Jacobian arguments and preserves its previous fit after callback failure."""
        fail = [""]
        failure = LookupError("original nonlinear callback failure")

        def response(parameters: FloatArray, samples: FloatArray) -> FloatArray:
            """Return the affine response and mutate only copied native parameter and design arrays."""
            if fail[0] == "response":
                raise failure
            result: FloatArray = parameters[0] + parameters[1] * samples[:, 0]
            parameters[:] = 99.0
            samples[:] = 99.0
            return result

        def jacobian(parameters: FloatArray, samples: FloatArray) -> FloatArray:
            """Return exact affine derivatives with respect to intercept and slope."""
            if fail[0] == "jacobian":
                raise failure
            result = np.column_stack((np.ones(samples.shape[0]), samples[:, 0]))
            parameters[:] = 99.0
            samples[:] = 99.0
            return result

        model = Surrogate("nonlinear", options={"initial_parameters": [0.0, 0.0],
                          "fit_failure_action": "error"}, response=response, jacobian=jacobian)
        model.fit([[0.0], [1.0], [2.0]], [[1.0], [3.0], [5.0]])
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[7.0]], atol=1e-6)
        fail[0] = "response"
        with self.assertRaises(LookupError) as raised:
            model.predict([[3.0]])
        self.assertIs(raised.exception, failure)
        fail[0] = "jacobian"
        with self.assertRaises(LookupError) as raised:
            model.fit([[0.0], [1.0], [2.0]], [[2.0], [4.0], [6.0]])
        self.assertIs(raised.exception, failure)
        fail[0] = ""
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[7.0]], atol=1e-6)

    def test_callback_factory_fit_and_prediction_keep_original_errors_and_accepted_state(self) -> None:
        """A fresh-model Python adapter owns all callback arrays and preserves accepted state and original factory/fit/predict failures."""
        fail = [""]
        failure = LookupError("original model callback failure")
        created = [0]

        class FormulaModel:
            """Return an analytical affine fixture while mutating only copied callback inputs."""

            def __init__(self) -> None:
                """Start with no fitted response columns."""
                self.outputs: int = 0

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept the analytical fixture's response width and mutate owned designs, responses, and weights."""
                if fail[0] == "fit":
                    raise failure
                self.outputs = measures.shape[1]
                samples[:] = 99.0
                measures[:] = 99.0
                if weights is not None:
                    weights[:] = 99.0

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return y=1+2x in each fitted output without inferred uncertainty."""
                if fail[0] == "predict":
                    raise failure
                result = np.repeat(1.0 + 2.0 * samples[:, :1], self.outputs, axis=1)
                samples[:] = 99.0
                if fail[0] == "raw_prediction":
                    return cast(Prediction, result)
                return Prediction(result)

        def factory() -> FormulaModel:
            """Create a fresh fixture model or raise the original factory failure."""
            if fail[0] == "factory":
                raise failure
            created[0] += 1
            return FormulaModel()

        model = CallbackSurrogate(factory, n_predictors=1)
        model.fit([[0.0], [1.0]], [[1.0], [3.0]], weights=[1.0, 2.0])
        data = model.training_data
        assert data is not None
        np.testing.assert_array_equal(data["samples"], [[0.0], [1.0]])
        np.testing.assert_array_equal(data["measures"], [[1.0], [3.0]])
        np.testing.assert_array_equal(data["sample_weights"], [1.0, 2.0])
        np.testing.assert_allclose(model.predict([[2.0]]).mean, [[5.0]])
        for operation in ("factory", "fit", "predict"):
            fail[0] = operation
            with self.subTest(operation=operation):
                try:
                    if operation == "predict":
                        model.predict([[2.0]])
                    else:
                        model.fit([[0.0], [1.0]], [[7.0], [9.0]])
                except LookupError as raised:
                    self.assertIs(raised, failure)
                    traceback = raised.__traceback__
                    names: list[str] = []
                    while traceback is not None:
                        names.append(traceback.tb_frame.f_code.co_name)
                        traceback = traceback.tb_next
                    self.assertIn(operation, names)
                else:
                    self.fail("callback adapter did not restore the original Python exception")
            fail[0] = ""
            np.testing.assert_allclose(model.predict([[2.0]]).mean, [[5.0]])
        self.assertEqual(created[0], 2)
        fail[0] = "raw_prediction"
        with self.assertRaises(TypeError):
            model.predict([[2.0]])
        fail[0] = ""
        np.testing.assert_allclose(model.predict([[2.0]]).mean, [[5.0]])
        with self.assertRaises(TypeError):
            CallbackSurrogate(factory, n_predictors=cast(int, True))

    def test_callback_models_participate_in_native_validation_selection_and_learning(self) -> None:
        """Native consumer traits create fresh callback models and return the appropriate explicit Python class."""
        class FormulaModel:
            """Predict a fixed affine response so native workflow orchestration has an analytical reference."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept copied fixture observations without implementing a numerical fitting algorithm."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return the known affine response without fabricated predictive uncertainty."""
                return Prediction(1.0 + 2.0 * samples)

        model = CallbackSurrogate(FormulaModel, n_predictors=1)
        samples = np.arange(6.0)[:, None]
        measures = 1.0 + 2.0 * samples
        validation = cross_validate(model, samples, measures, options={"folds": 3, "shuffle": False})
        self.assertIsInstance(validation["model"], CallbackSurrogate)
        self.assertIsNone(model.training_data)
        np.testing.assert_allclose(validation["predictions"], measures)
        selection = select_model([("callback", model), ("constant", Surrogate("polynomial", options={"degree": 0}))],
                                 samples, measures, options={"validation": {"folds": 3, "shuffle": False}})
        self.assertEqual(selection["selected_index"], 0)
        np.testing.assert_allclose(selection["model"].predict([[7.0]]).mean, [[15.0]])

        def evaluate(samples: FloatArray) -> FloatArray:
            """Return analytical physical responses for one native distance-exploration round."""
            return 1.0 + 2.0 * samples

        learning = train_active(model, evaluate, DesignBox([0.0], [1.0]),
                                initial_designs=[[0.0], [1.0]], initial_measures=[[1.0], [3.0]],
                                strategy="distance", options={"iterations": 1, "candidate_count": 3}, seed=2)
        self.assertEqual(learning["model_fits"], 2)
        self.assertEqual(learning["evaluated_rows"], 1)
        self.assertIsInstance(learning["model"], CallbackSurrogate)

    def test_callable_candidates_join_the_family_search_by_position_name(self) -> None:
        """Protect callable entries of kernel_candidates and basis_candidates.

        A callable affine trend joins the basis axis under the name python_trend_1 (its list position), and the
        family search scores it beside the built-in zero basis. A fixed trend together with a callable basis list
        raises ValueError. Regression: callable entries are rejected as unknown names, or they get another name,
        or the typed provenance records name other keys than the runtime kebab-case keys.
        """
        calls: list[int] = []

        def affine(samples: FloatArray) -> FloatArray:
            """Return intercept and coordinate basis columns and count the call."""
            calls.append(len(samples))
            return np.column_stack((np.ones(samples.shape[0]), samples[:, 0]))

        model = Surrogate("gaussian-process", options={"kernel_candidates": ["squared_exponential"],
                          "basis_candidates": ["zero", affine], "optimize_hyperparameters": False,
                          "standardize": False, "fit_failure_action": "error"})
        samples = np.linspace(0.0, 4.0, 9)[:, None]
        model.fit(samples, 1.0 + 2.0 * samples)
        self.assertTrue(calls)
        diagnostics = cast(GaussianProcessFitDiagnostics, model.diagnostics)
        output = diagnostics["outputs"][0]
        # The native serializer names the provenance variants in kebab case.
        bases: list[object] = [score["basis"] for score in output["model_selection_scores"]]
        self.assertIn({"builtin-trend": "zero"}, bases)
        self.assertIn({"native-callback": {"name": "python_trend_1"}}, bases)
        kernels: list[object] = [score["kernel"] for score in output["model_selection_scores"]]
        self.assertIn({"builtin-covariance": "squared_exponential"}, kernels)
        typed_keys = (GaussianBuiltinCovarianceProvenance.__required_keys__ | GaussianBuiltinTrendProvenance.__required_keys__
                      | GaussianCallbackComponentProvenance.__required_keys__)
        self.assertEqual(typed_keys, frozenset({"builtin-covariance", "builtin-trend", "native-callback"}))
        with self.assertRaisesRegex(ValueError, "supply one"):
            Surrogate("gaussian-process", options={"basis_candidates": [affine]}, trend=affine)

    def test_per_output_starts_fit_each_output_from_its_own_vector(self) -> None:
        """Protect the nested list form of the nonlinear initial_parameters option.

        One start per output lets the outputs use parameter vectors of different lengths: a constant for the
        first output and an affine response for the second. A start count other than the output count raises
        ValueError at the fit. Regression: the nested list is rejected or flattened into one shared start.
        """

        def response(parameters: FloatArray, samples: FloatArray) -> FloatArray:
            """Return a constant for one parameter and an affine response for two parameters."""
            value = np.full(samples.shape[0], parameters[0])
            if len(parameters) > 1:
                value = value + parameters[1] * samples[:, 0]
            return value

        samples = [[0.0], [1.0], [2.0]]
        measures = [[3.0, 1.0], [3.0, 3.0], [3.0, 5.0]]
        model = Surrogate("nonlinear", options={"initial_parameters": [[0.0], [0.0, 0.0]],
                          "fit_failure_action": "error"}, response=response)
        model.fit(samples, measures)
        np.testing.assert_allclose(model.predict([[3.0]]).mean, [[3.0, 7.0]], atol=1e-6)
        mismatched = Surrogate("nonlinear", options={"initial_parameters": [[0.0], [0.0], [0.0]],
                               "fit_failure_action": "error"}, response=response)
        with self.assertRaises(ValueError):
            mismatched.fit(samples, measures)


if __name__ == "__main__":
    unittest.main()
