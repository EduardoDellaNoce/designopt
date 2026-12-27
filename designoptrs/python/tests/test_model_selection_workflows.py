"""Protect native family fitting, held-out scores, independent feature selection, and model-selection evidence."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from designoptrs import CallbackSurrogate, Prediction, Surrogate, cross_validate, regression_metrics, select_model
from designoptrs.contracts import CrossValidationOptions, CrossValidationResult, ModelSelectionValidation, SurrogateKind, SurrogateOptions, TreeGrowthOptions

FloatArray = NDArray[np.float64]


class _OwnershipPredictor(Protocol):
    """Describe the callback prediction signature for the ownership fixture's observable property lookup."""

    def __call__(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
        """Return the native backend's prediction for finite sample-major rows."""
        ...


class _OwnershipModel:
    """Count provider and attribute work while a native constant regressor performs all fitting."""

    def __init__(self) -> None:
        """Create an unfitted native backend and optional re-entry hooks."""
        self.backend = Surrogate("linear", options={"include_intercept": False})
        self.fit_calls = 0
        self.predict_reads = 0
        self.fit_hook: Callable[[], None] | None = None
        self.lookup_hook: Callable[[], None] | None = None

    def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
        """Count one ordinary/vector provider call, then fit the native backend."""
        self.fit_calls += 1
        if self.fit_hook is not None:
            self.fit_hook()
        self.backend.fit(samples, measures, weights=weights)

    def quadratic_fit(self, samples: FloatArray, measures: FloatArray, matrix: FloatArray) -> None:
        """Count one matrix provider call and delegate intact quadratic fitting and PSD checks to native linear GLS."""
        self.fit_calls += 1
        if self.fit_hook is not None:
            self.fit_hook()
        self.backend.fit_generalized(samples, measures, matrix)

    @property
    def predict(self) -> _OwnershipPredictor:
        """Observe attribute lookup before returning the native-backed prediction callback."""
        self.predict_reads += 1
        if self.lookup_hook is not None:
            self.lookup_hook()
        return self._predict

    def _predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
        """Return the actual native finite prediction without a Python numerical algorithm."""
        return self.backend.predict(samples, latent=latent)


def _ownership_validation(template: CallbackSurrogate, route: str, *, retain_folds: bool = True) -> CrossValidationResult:
    """Run two native held-out fits and one final fit for the selected ordinary, vector, or quadratic route."""
    options: CrossValidationOptions = {"folds": 2, "shuffle": False, "retain_folds": retain_folds}
    samples = np.ones((4, 1))
    measures = [[0.0], [10.0], [20.0], [30.0]]
    if route == "quadratic":
        options["training_weights"] = np.eye(4)
    if route == "vector":
        options["training_weights"] = np.ones(4)
    return cross_validate(template, samples, measures, options=options)


class CallbackOwnershipWorkflows(unittest.TestCase):
    """Protect template-local accepted and in-flight identity claims without retaining released models."""

    def test_retained_validation_clones_reject_reuse_before_second_provider_or_attribute_lookup(self) -> None:
        """Ordinary, vector, and matrix folds preserve the first accepted fit when a factory returns its live model again."""
        for route in ("ordinary", "vector", "quadratic"):
            with self.subTest(route=route):
                shared = _OwnershipModel()

                def factory() -> _OwnershipModel:
                    """Deliberately return the same model to sibling validation clones."""
                    return shared

                template = CallbackSurrogate(factory, generalized_fit=_OwnershipModel.quadratic_fit)
                with self.assertRaises(TypeError):
                    _ownership_validation(template, route)
                self.assertEqual(shared.fit_calls, 1)
                self.assertEqual(shared.predict_reads, 2)
                self.assertIsNone(template.training_data)
                np.testing.assert_allclose(shared.backend.predict([[1.0]]).mean, [[20.0]])
                data = shared.backend.training_data
                assert data is not None
                np.testing.assert_array_equal(data["measures"], [[10.0], [30.0]])

    def test_released_fold_identity_and_distinct_fresh_models_remain_usable(self) -> None:
        """Weak claims permit reuse after unretained folds and preserve independent predictions for retained distinct models."""
        for route in ("ordinary", "vector", "quadratic"):
            for reuse in (True, False):
                with self.subTest(route=route, reuse=reuse):
                    shared = _OwnershipModel()

                    def factory() -> _OwnershipModel:
                        """Reuse only released models or create a distinct native-backed model for every fit."""
                        return shared if reuse else _OwnershipModel()

                    template = CallbackSurrogate(factory, generalized_fit=_OwnershipModel.quadratic_fit)
                    result = _ownership_validation(template, route, retain_folds=not reuse)
                    self.assertEqual(result["model_fits"], 3)
                    np.testing.assert_allclose(result["predictions"][:, 0], [20.0, 10.0, 20.0, 10.0])
                    assert result["model"] is not None
                    np.testing.assert_allclose(result["model"].predict([[1.0]]).mean, [[15.0]])
                    if reuse:
                        self.assertIsNone(result["folds"])
                        self.assertEqual(shared.fit_calls, 3)
                    else:
                        folds = result["folds"]
                        assert folds is not None
                        for fold in folds:
                            np.testing.assert_allclose(fold["model"].predict(np.ones((2, 1))).mean,
                                                       fold["predictions"].mean)

    def test_failed_fit_releases_reservation_preserves_original_error_and_accepted_state(self) -> None:
        """A failed fresh candidate can retry; its original error and the template's successful prior fit remain intact."""
        for route in ("ordinary", "vector", "quadratic"):
            with self.subTest(route=route):
                previous, retry = _OwnershipModel(), _OwnershipModel()
                pending = [previous, retry, retry]

                def factory() -> _OwnershipModel:
                    """Offer the failed candidate again before supplying distinct later fold models."""
                    return pending.pop(0) if pending else _OwnershipModel()

                failure = LookupError("original reserved candidate failure")

                def fail() -> None:
                    """Raise the exact provider failure before changing the native backend."""
                    raise failure

                template = CallbackSurrogate(factory, generalized_fit=_OwnershipModel.quadratic_fit)
                template.fit([[1.0], [1.0]], [[40.0], [60.0]])
                before = template.predict([[1.0]]).mean
                retry.fit_hook = fail
                try:
                    _ownership_validation(template, route)
                except LookupError as raised:
                    self.assertIs(raised, failure)
                    frames: list[str] = []
                    traceback = raised.__traceback__
                    while traceback is not None:
                        frames.append(traceback.tb_frame.f_code.co_name)
                        traceback = traceback.tb_next
                    self.assertIn("fail", frames)
                else:
                    self.fail("the original provider error was not restored")
                np.testing.assert_array_equal(template.predict([[1.0]]).mean, before)
                retry.fit_hook = None
                result = _ownership_validation(template, route)
                self.assertEqual(retry.fit_calls, 2)
                self.assertEqual(result["model_fits"], 3)
                assert result["model"] is not None
                np.testing.assert_allclose(result["model"].predict([[1.0]]).mean, [[15.0]])
                np.testing.assert_array_equal(template.predict([[1.0]]).mean, before)

    def test_reentrant_factory_attribute_and_provider_observe_shared_identity_claims(self) -> None:
        """Nested factories establish claims; later attribute/provider re-entry cannot fit an already reserved model."""
        for route in ("ordinary", "quadratic"):
            for stage in ("factory", "attribute", "provider"):
                with self.subTest(route=route, stage=stage):
                    shared = _OwnershipModel()
                    templates: list[CallbackSurrogate] = []
                    entered = [False]
                    rejected = [0]

                    def attempt_nested_fit() -> None:
                        """Reject nested fitting before its provider can change the outer candidate."""
                        if not entered[0]:
                            entered[0] = True
                            with self.assertRaises(TypeError):
                                templates[0].fit([[1.0], [1.0]], [[100.0], [100.0]])
                            rejected[0] += 1

                    def factory() -> _OwnershipModel:
                        """Accept a nested model before returning it, or return the outer candidate for a re-entry probe."""
                        if stage == "factory" and not entered[0]:
                            entered[0] = True
                            templates[0].fit([[1.0], [1.0]], [[100.0], [100.0]])
                        return shared

                    if stage == "attribute":
                        shared.lookup_hook = attempt_nested_fit
                    elif stage == "provider":
                        shared.fit_hook = attempt_nested_fit
                    template = CallbackSurrogate(factory, generalized_fit=_OwnershipModel.quadratic_fit)
                    templates.append(template)
                    with self.assertRaises(TypeError):
                        _ownership_validation(template, route)
                    self.assertEqual(shared.fit_calls, 1)
                    if stage == "factory":
                        np.testing.assert_allclose(template.predict([[1.0]]).mean, [[100.0]])
                    else:
                        self.assertEqual(rejected[0], 1)
                        self.assertIsNone(template.training_data)
                        np.testing.assert_allclose(shared.backend.predict([[1.0]]).mean, [[20.0]])

    def test_estimator_reentrant_ordinary_and_matrix_providers_reject_underlying_identity_before_second_call(self) -> None:
        """Distinct internal wrappers cannot reuse the same in-flight estimator or replace the source adapter's prior fit."""
        from designoptrs import estimator_surrogate

        for route in ("ordinary", "quadratic"):
            with self.subTest(route=route):
                previous = Surrogate("linear", options={"include_intercept": False})
                candidate = Surrogate("linear", options={"include_intercept": False})
                pending = [previous, candidate, candidate]
                templates: list[CallbackSurrogate] = []
                entered = [True]
                provider_calls = [0]

                def factory() -> Surrogate:
                    """Return the same actual estimator through distinct internal callback wrappers during re-entry."""
                    return pending.pop(0) if pending else Surrogate("linear", options={"include_intercept": False})

                def reenter() -> None:
                    """Count actual provider calls and attempt nested fitting once."""
                    provider_calls[0] += 1
                    if not entered[0]:
                        entered[0] = True
                        templates[0].fit([[1.0], [1.0]], [[100.0], [100.0]])

                def fit(model: Surrogate, samples: FloatArray, measures: FloatArray, weights: FloatArray | None) -> None:
                    """Attempt re-entry before forwarding the ordinary native fit."""
                    reenter()
                    model.fit(samples, measures, weights=weights)

                def generalized(model: Surrogate, samples: FloatArray, measures: FloatArray, matrix: FloatArray) -> None:
                    """Attempt re-entry before forwarding intact native quadratic fitting."""
                    reenter()
                    model.fit_generalized(samples, measures, matrix)

                def predict(model: Surrogate, samples: FloatArray, latent: bool) -> Prediction:
                    """Return the estimator's actual native prediction."""
                    return model.predict(samples, latent=latent)

                template = estimator_surrogate(factory, fit=fit, predict=predict, generalized_fit=generalized)
                templates.append(template)
                template.fit([[1.0], [1.0]], [[40.0], [60.0]])
                before = template.predict([[1.0]]).mean
                entered[0] = False
                provider_calls[0] = 0
                with self.assertRaises(TypeError):
                    _ownership_validation(template, route)
                self.assertEqual(provider_calls[0], 1)
                np.testing.assert_array_equal(template.predict([[1.0]]).mean, before)
                data = template.training_data
                assert data is not None
                np.testing.assert_array_equal(data["measures"], [[40.0], [60.0]])


class ModelSelectionWorkflows(unittest.TestCase):
    """Use affine and quadratic fixtures with analytically known model behavior."""

    def test_arbitrary_estimator_adapters_use_native_validation_and_policy_selection(self) -> None:
        """Explicit adapters support a minimal estimator signature while native folds, weights, losses, and fits remain observable."""
        from designoptrs import Prediction, estimator_surrogate

        created: list[MinimalEstimator] = []
        weights_seen: list[FloatArray | None] = []

        class MinimalEstimator:
            """Expose ordinary fit/predict methods without the callback protocol's keyword controls."""

            def fit(self, samples: FloatArray, measures: FloatArray) -> MinimalEstimator:
                """Accept the analytical fixture and mutate only adapter-owned numerical arrays."""
                samples[:] = 99.0
                measures[:] = 99.0
                return self

            def predict(self, samples: FloatArray) -> FloatArray:
                """Return the known affine fixture without implementing a numerical fit algorithm."""
                return 1.0 + 2.0 * samples

        def factory() -> MinimalEstimator:
            """Create one independent estimator for each native fit."""
            model = MinimalEstimator()
            created.append(model)
            return model

        def fit(model: MinimalEstimator, samples: FloatArray, measures: FloatArray, weights: FloatArray | None) -> None:
            """Record native subset weights and adapt the estimator's ordinary positional fit method."""
            weights_seen.append(None if weights is None else weights.copy())
            model.fit(samples, measures)
            if weights is not None:
                weights[:] = 99.0

        def predict(model: MinimalEstimator, samples: FloatArray, latent: bool) -> Prediction:
            """Explicitly convert ordinary estimator output to a strict native Prediction without uncertainty."""
            result = model.predict(samples)
            samples[:] = 99.0
            return Prediction(result)

        adapter = estimator_surrogate(factory, fit=fit, predict=predict)
        samples = np.arange(4.0)[:, None]
        measures = 1.0 + 2.0 * samples
        sample_weights = np.array([1.0, 2.0, 3.0, 4.0])
        validation = cross_validate(adapter, samples, measures, options={"folds": 2, "shuffle": False,
                                                                        "training_weights": sample_weights,
                                                                        "diagnostic_weights": sample_weights})
        self.assertEqual(validation["model_fits"], 3)
        self.assertEqual(len(created), 3)
        self.assertIsNone(adapter.training_data)
        np.testing.assert_allclose(validation["predictions"], measures)
        folds = validation["folds"]
        assert folds is not None
        for fold, received in zip(folds, weights_seen[:-1], strict=True):
            assert received is not None
            np.testing.assert_array_equal(received, sample_weights[fold["training_indices"]])
            data = fold["model"].training_data
            assert data is not None
            np.testing.assert_array_equal(data["sample_weights"], received)
        np.testing.assert_array_equal(weights_seen[-1], sample_weights)
        assert validation["model"] is not None
        final_data = validation["model"].training_data
        assert final_data is not None
        np.testing.assert_array_equal(final_data["sample_weights"], sample_weights)
        np.testing.assert_array_equal(sample_weights, [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(samples, np.arange(4.0)[:, None])

        def loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Supply an explicit absolute-error scoring policy to the native selection driver."""
            return float(np.mean(np.abs(truth - predicted)))

        selection = select_model([("estimator", adapter), ("constant", Surrogate("polynomial", options={"degree": 0}))],
                                 samples, measures, options={"validation": {"folds": 2, "shuffle": False}}, loss=loss)
        self.assertEqual(selection["selected_index"], 0)
        self.assertEqual(selection["model_fits"], 5)
        prediction = selection["model"].predict([[5.0]])
        np.testing.assert_allclose(prediction.mean, [[11.0]])
        self.assertIsNone(prediction.standard_deviation)

    def test_estimator_bridge_errors_and_live_reuse_preserve_accepted_model(self) -> None:
        """Factory/adapter errors keep their identity, and a live accepted estimator cannot be reused for transactional replacement."""
        from designoptrs import Prediction, estimator_surrogate

        mode = ["valid"]
        created: list[FixtureEstimator] = []
        failure = LookupError("original arbitrary-estimator failure")

        class FixtureEstimator:
            """Represent the known affine response with no numerical fitting algorithm."""

            def predict(self, samples: FloatArray) -> FloatArray:
                """Return the fixed analytical response."""
                return 1.0 + 2.0 * samples

        def factory() -> FixtureEstimator:
            """Return a new estimator, raise an original error, or deliberately violate fresh ownership."""
            if mode[0] == "factory":
                raise failure
            if mode[0] == "reuse":
                return created[0]
            result = FixtureEstimator()
            created.append(result)
            return result

        def fit(model: FixtureEstimator, samples: FloatArray, measures: FloatArray, weights: FloatArray | None) -> None:
            """Raise the original fit-adapter error when requested."""
            if mode[0] == "fit":
                raise failure

        def predict(model: FixtureEstimator, samples: FloatArray, latent: bool) -> Prediction:
            """Return explicit native prediction evidence or raise the original prediction-adapter error."""
            if mode[0] == "predict":
                raise failure
            return Prediction(model.predict(samples))

        adapter = estimator_surrogate(factory, fit=fit, predict=predict)
        adapter.fit([[0.0], [1.0]], [[1.0], [3.0]])
        for operation in ("factory", "fit", "predict"):
            mode[0] = operation
            with self.subTest(operation=operation):
                try:
                    if operation == "predict":
                        adapter.predict([[2.0]])
                    else:
                        adapter.fit([[0.0], [1.0]], [[7.0], [9.0]])
                except LookupError as raised:
                    self.assertIs(raised, failure)
                    names: list[str] = []
                    traceback = raised.__traceback__
                    while traceback is not None:
                        names.append(traceback.tb_frame.f_code.co_name)
                        traceback = traceback.tb_next
                    self.assertIn(operation, names)
                else:
                    self.fail("estimator bridge did not restore the original Python error")
            mode[0] = "valid"
            np.testing.assert_allclose(adapter.predict([[2.0]]).mean, [[5.0]])
        mode[0] = "reuse"
        with self.assertRaises(TypeError):
            adapter.fit([[0.0], [1.0]], [[7.0], [9.0]])
        mode[0] = "valid"
        np.testing.assert_allclose(adapter.predict([[2.0]]).mean, [[5.0]])
        with self.assertRaises(TypeError):
            estimator_surrogate(factory, fit=fit, predict=predict, n_predictors=True)

    def test_estimator_fitting_weights_change_fold_and_final_native_fits_only_when_enabled(self) -> None:
        """Diagnostic-only weights keep unweighted fits; explicit fitting weights reach a native constant-regression backend."""
        from designoptrs import Prediction, estimator_surrogate

        received: list[FloatArray | None] = []

        def factory() -> Surrogate:
            """Create a fresh native constant regressor behind the arbitrary-estimator bridge."""
            return Surrogate("polynomial", options={"degree": 0})

        def fit(model: Surrogate, samples: FloatArray, measures: FloatArray, weights: FloatArray | None) -> None:
            """Forward every supplied fitting weight to the native numerical backend, then mutate only the callback copy."""
            received.append(None if weights is None else weights.copy())
            model.fit(samples, measures, weights=weights)
            if weights is not None:
                weights[:] = 99.0

        def predict(model: Surrogate, samples: FloatArray, latent: bool) -> Prediction:
            """Return the backend's actual constant prediction without a Python fitting algorithm."""
            return model.predict(samples, latent=latent)

        cases: tuple[tuple[bool, float, tuple[float, ...]], ...] = (
            (False, 15.0, (20.0, 10.0, 20.0, 10.0)),
            (True, 20.0, (25.0, 10.0, 25.0, 10.0)),
        )
        for fitting_enabled, final_mean, held_out in cases:
            with self.subTest(training_weights=fitting_enabled):
                received.clear()
                result = cross_validate(estimator_surrogate(factory, fit=fit, predict=predict),
                                        np.zeros((4, 1)), [[0.0], [10.0], [20.0], [30.0]],
                                        options={"folds": 2, "shuffle": False, "diagnostic_weights": [1.0, 1.0, 1.0, 3.0],
                                                 "training_weights": [1.0, 1.0, 1.0, 3.0] if fitting_enabled else None})
                np.testing.assert_allclose(result["predictions"][:, 0], held_out)
                assert result["model"] is not None
                np.testing.assert_allclose(result["model"].predict([[0.0]]).mean, [[final_mean]])
                self.assertEqual(result["model_fits"], 3)
                self.assertEqual(len(received), 3)
                if fitting_enabled:
                    np.testing.assert_array_equal(received[-1], [1.0, 1.0, 1.0, 3.0])
                else:
                    self.assertTrue(all(weights is None for weights in received))

    def test_explicit_validation_plan_keeps_literal_training_sets_and_copied_loss_alignment(self) -> None:
        """A non-complement plan trains literal rows and reconstructs predictions in accepted input order before custom loss."""
        from designoptrs import CallbackSurrogate, Prediction, ValidationPlan

        batches: list[FloatArray] = []
        losses: list[tuple[FloatArray, FloatArray]] = []

        class FirstResponseModel:
            """Predict the first fitted response so each literal training set has an observable result."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Record owned literal fit rows and copy the first response."""
                batches.append(samples.copy())
                self.value = float(measures[0, 0])

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return a constant mean without uncertainty evidence."""
                return Prediction(np.full((len(samples), 1), self.value))

        def loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Score copied aligned arrays, then mutate only the copies supplied to the custom loss."""
            losses.append((truth.copy(), predicted.copy()))
            result = float(np.mean(np.abs(truth - predicted)))
            truth[:] = 99.0
            predicted[:] = 99.0
            return result

        plan = ValidationPlan(4, [{"training_indices": [2], "validation_indices": [1, 0]},
                                  {"training_indices": [0], "validation_indices": [3, 2]}])
        copied = plan.folds
        copied[0]["training_indices"] = [3]
        self.assertEqual(plan.folds[0]["training_indices"], [2])
        result = select_model([("first", CallbackSurrogate(FirstResponseModel))],
                              [[0.0], [np.nan], [1.0], [2.0], [3.0]],
                              [[1.0], [999.0], [2.0], [3.0], [4.0]], options={"plan": plan}, loss=loss)
        self.assertEqual(result["model_fits"], 3)
        self.assertEqual(result["scores"][0]["loss"], 2.0)
        self.assertEqual([batch[:, 0].tolist() for batch in batches], [[2.0], [0.0], [0.0, 1.0, 2.0, 3.0]])
        self.assertEqual(len(losses), 2)
        np.testing.assert_array_equal(losses[0][0], losses[0][1])
        np.testing.assert_array_equal(losses[1][0], [[1.0], [2.0], [3.0], [4.0]])
        np.testing.assert_array_equal(losses[1][1], [[3.0], [3.0], [1.0], [1.0]])

    def test_validation_plan_and_custom_loss_reject_invalid_controls_and_keep_errors(self) -> None:
        """Plan controls stay strict and custom loss preflight preserves original Python errors before any model fit."""
        from designoptrs import ValidationPlan
        from designoptrs.contracts import ValidationSplit

        folds: list[ValidationSplit] = [{"training_indices": [1], "validation_indices": [0]},
                                        {"training_indices": [0], "validation_indices": [1]}]
        with self.assertRaises(TypeError):
            ValidationPlan(True, folds)
        with self.assertRaises(TypeError):
            ValidationPlan(2, [{"training_indices": [True], "validation_indices": [0]},
                               {"training_indices": [0], "validation_indices": [1]}])
        plan = ValidationPlan(2, folds)
        failure = LookupError("original custom selection loss")

        def broken_loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Raise the original loss failure instance during native preflight."""
            raise failure

        with self.assertRaises(LookupError) as raised:
            select_model([("linear", Surrogate())], [[0.0], [1.0]], [[0.0], [1.0]],
                         options={"plan": plan}, loss=broken_loss)
        self.assertIs(raised.exception, failure)

        def boolean_loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Return a Boolean value, which the strict real-scalar callback boundary rejects."""
            return True

        with self.assertRaises(TypeError):
            select_model([("linear", Surrogate())], [[0.0], [1.0]], [[0.0], [1.0]],
                         options={"plan": plan}, loss=boolean_loss)

        def infinite_loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Return an invalid infinite score, distinct from a numerical model-fit failure."""
            return float("inf")

        with self.assertRaises(ValueError):
            select_model([("linear", Surrogate())], [[0.0], [1.0]], [[0.0], [1.0]],
                         options={"plan": plan}, loss=infinite_loss)
        # Selection keeps no fold evidence and always refits on all rows, so these options do not exist.
        for name in ("retain_folds", "refit_all_rows"):
            with self.assertRaisesRegex(ValueError, f"unknown model-selection validation option: {name}"):
                select_model([("linear", Surrogate())], [[0.0], [1.0]], [[0.0], [1.0]],
                             options={"validation": cast(ModelSelectionValidation, {name: True})})

    def test_new_native_families_fit_multiple_outputs_without_fabricated_uncertainty(self) -> None:
        """Every additional family trains native multi-output responses and retains its previous fit after invalid replacement data."""
        cases: tuple[tuple[SurrogateKind, SurrogateOptions, float], ...] = (
            ("kernel-ridge", {"kernel": "linear", "alpha": 0.0, "standardize": False}, 1e-8),
            ("support-vector-regression", {"kernel": "linear", "c": 100.0, "epsilon": 0.01}, 0.02),
            ("regression-tree", {}, 1e-8),
            ("ensemble-tree", {"trees": 3, "bootstrap": False}, 1e-8),
            ("neural-network", {"hidden_layer_sizes": [], "l2_regularization": 0.0}, 1e-8),
            ("nonlinear", {}, 1e-6),
            ("stepwise-linear", {"upper": "linear"}, 1e-8),
        )
        samples = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        measures = np.column_stack((2.0 * samples[:, 0], -samples[:, 0]))
        for kind, options, tolerance in cases:
            with self.subTest(kind=kind):
                model = Surrogate(kind, options=options)
                self.assertIsNone(model.diagnostics)
                model.fit(samples, measures)
                prediction = model.predict(samples)
                np.testing.assert_allclose(prediction.mean, measures, atol=tolerance)
                self.assertIsNone(prediction.standard_deviation)
                self.assertIsNone(prediction.uncertainty_kind)
                self.assertIsNotNone(model.diagnostics)
                with self.assertRaises(ValueError):
                    model.fit([[np.nan]], [[1.0, 2.0]])
                np.testing.assert_allclose(model.predict(samples).mean, prediction.mean)
        with self.assertRaises(TypeError):
            Surrogate("neural-network", options={"hidden_layer_sizes": [cast(int, True)]})
        # A forest draws from its own seed, so its tree options have no seed.
        with self.assertRaisesRegex(ValueError, "unknown ensemble_tree tree option: seed"):
            Surrogate("ensemble-tree", options={"tree": cast(TreeGrowthOptions, {"seed": 1})})

    def test_cross_validation_aligns_filtered_rows_groups_and_zero_scoring_evidence(self) -> None:
        """One held-out fold has no scoring weight; its metrics remain None while aligned predictions and exact counts remain available."""
        samples = np.arange(7.0)[:, None]
        samples[6, 0] = np.nan
        measures = 1.0 + 2.0 * np.arange(7.0)[:, None]
        model = Surrogate()
        result = cross_validate(model, samples, measures, options={"partition": [0, 1, 2, 0, 1, 2, 0],
                                "diagnostic_weights": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]})
        np.testing.assert_array_equal(result["accepted_rows"], list(range(6)))
        np.testing.assert_allclose(result["predictions"], measures[:6], atol=1e-10)
        self.assertEqual(result["model_fits"], 4)
        self.assertIsNone(result["fold_metrics"][0])
        self.assertIsNone(model.training_data)
        self.assertEqual(len(result["folds"] or []), 3)
        result["predictions"][:] = 99.0
        assert result["model"] is not None
        np.testing.assert_allclose(result["model"].predict([[7.0]]).mean, [[15.0]], atol=1e-10)

    def test_native_selection_chooses_quadratic_by_held_out_loss(self) -> None:
        """A degree-two model has zero held-out squared error for a quadratic response, unlike an affine model."""
        samples = np.arange(9.0)[:, None]
        measures = samples**2
        result = select_model([("affine", Surrogate()), ("quadratic", Surrogate("polynomial", options={"degree": 2}))],
                              samples, measures, options={"validation": {"folds": 3, "shuffle": False}})
        self.assertEqual(result["selected_index"], 1)
        self.assertEqual(result["model_fits"], 7)
        scores = result["scores"]
        self.assertIsNone(scores[1]["numerical_failure"])
        assert scores[0]["loss"] is not None and scores[1]["loss"] is not None
        self.assertLess(scores[1]["loss"], scores[0]["loss"])
        np.testing.assert_allclose(result["model"].predict([[9.0]]).mean, [[81.0]], atol=1e-8)

    def test_stepwise_outputs_select_independent_terms(self) -> None:
        """Partial F-tests select each output's main effect and retain accepted p-value evidence."""
        first = np.arange(12.0)
        second = np.tile([-1.0, 2.0, 0.0, 1.0], 3)
        samples = np.column_stack((first, second))
        measures = np.column_stack((1.0 + 2.0 * first, 3.0 - second))
        model = Surrogate("stepwise-linear", options={"upper": "linear", "retain_history": True})
        model.fit(samples, measures)
        assert model.selected_terms is not None
        self.assertIn([0], model.selected_terms[0])
        self.assertIn([1], model.selected_terms[1])
        np.testing.assert_allclose(model.predict(samples).mean, measures, atol=1e-9)
        diagnostics = model.diagnostics
        assert diagnostics is not None and diagnostics["kind"] == "stepwise-linear"
        self.assertGreater(diagnostics["least_squares_fits"], 2)
        self.assertTrue(all(output["history"] for output in diagnostics["outputs"]))

    def test_stepwise_projection_screening_keeps_the_refit_selection(self) -> None:
        """Projection screening keeps the refit selection, reports its screening work, and rejects an unknown name."""
        rows = np.arange(40.0)
        x = np.column_stack([(rows * 3.0 % 40.0) / 39.0, (rows * 5.0 % 40.0) / 39.0, (rows * 7.0 % 40.0) / 39.0])
        noise = 0.05 * np.cos(7.0 * rows)
        y = np.column_stack([1.0 + 2.0 * x[:, 0] - x[:, 1] + 3.0 * x[:, 0] * x[:, 2] + noise, np.sin(3.0 * x[:, 1]) + noise])
        refit = Surrogate("stepwise-linear", options={"retain_history": True})
        projection = Surrogate("stepwise-linear", options={"retain_history": True, "screening": "projection"})
        refit.fit(x, y)
        projection.fit(x, y)
        assert refit.selected_terms is not None and refit.term_coefficients is not None
        self.assertIn([0, 2], refit.selected_terms[0])
        self.assertEqual(projection.selected_terms, refit.selected_terms)
        assert projection.term_coefficients is not None
        for screened, fitted in zip(projection.term_coefficients, refit.term_coefficients, strict=True):
            np.testing.assert_array_equal(screened, fitted)
        refit_evidence, projection_evidence = refit.diagnostics, projection.diagnostics
        assert refit_evidence is not None and refit_evidence["kind"] == "stepwise-linear"
        assert projection_evidence is not None and projection_evidence["kind"] == "stepwise-linear"
        self.assertEqual(refit_evidence["screening_projections"], 0)
        self.assertGreater(projection_evidence["screening_projections"], 0)
        self.assertLess(projection_evidence["least_squares_fits"], refit_evidence["least_squares_fits"])
        for screened_output, fitted_output in zip(projection_evidence["outputs"], refit_evidence["outputs"], strict=True):
            self.assertEqual(screened_output["history"], fitted_output["history"])
        with self.assertRaisesRegex(ValueError, "screening must be refit or projection"):
            Surrogate("stepwise-linear", options={"screening": "qr"})  # type: ignore[arg-type]

    def test_metrics_keep_undefined_mathematics_and_invalid_logarithms_visible(self) -> None:
        """A constant response has undefined R-squared; negative positive-weight values make logarithmic metrics unavailable."""
        result = regression_metrics([[1.0, -1.0], [1.0, 2.0]], [[1.0, -1.0], [1.0, 1.0]])
        self.assertTrue(np.isnan(result["r_squared"][0]))
        self.assertTrue(np.isnan(result["adjusted_r_squared"]).all())
        self.assertTrue(np.isnan(result["msle"][1]))
        self.assertEqual(result["invalid_log_outputs"], [1])
        np.testing.assert_allclose(result["mean_bias_error"], [0.0, 0.5])


class IndependentValidationWeights(unittest.TestCase):
    """Protect full matrix delivery, independent diagnostics, preflight work, and transactional provider failures."""

    def test_quadratic_callback_folds_preserve_both_axes_copies_and_raw_mapping(self) -> None:
        """Native filtering and fold selection deliver intact W; a native GLS backend produces the direct quadratic solution."""
        from designoptrs import CallbackSurrogate, Prediction

        batches: list[tuple[FloatArray, FloatArray]] = []

        class NativeModel:
            """Use the actual native linear solver rather than a Python numerical fitting algorithm."""

            def __init__(self) -> None:
                """Start an independent single constant-predictor native model."""
                self.backend = Surrogate("linear", options={"include_intercept": False})

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Forward ordinary or vector fitting to the native model."""
                self.backend.fit(samples, measures, weights=weights)

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return native finite prediction values and uncertainty metadata."""
                return self.backend.predict(samples, latent=latent)

        def generalized(model: NativeModel, samples: FloatArray, measures: FloatArray, matrix: FloatArray) -> None:
            """Apply native PSD validation and r^T W r fitting, then mutate only callback-owned copies."""
            batches.append((measures.copy(), matrix.copy()))
            model.backend.fit_generalized(samples, measures, matrix)
            samples[:] = 99.0
            measures[:] = 99.0
            matrix[:] = 99.0

        accepted = [0, 2, 3, 4]
        block = np.array([[2.0, 1.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 3.0]])
        matrix = np.eye(5)
        matrix[np.ix_(accepted, accepted)] = block
        template = CallbackSurrogate(NativeModel, generalized_fit=generalized)
        result = cross_validate(template, [[1.0], [np.nan], [1.0], [1.0], [1.0]],
                                [[0.0], [999.0], [10.0], [20.0], [30.0]],
                                options={"folds": 2, "shuffle": False, "training_weights": matrix,
                                         "diagnostic_weights": [4.0, 999.0, 1.0, 2.0, 3.0]})
        self.assertEqual(result["accepted_rows"], accepted)
        self.assertEqual(result["model_fits"], 3)
        self.assertIsNone(template.training_data)
        np.testing.assert_allclose(result["predictions"][:, 0], [22.0, 20.0 / 3.0, 22.0, 20.0 / 3.0])
        assert result["model"] is not None
        np.testing.assert_allclose(result["model"].predict([[1.0]]).mean, [[14.0]])
        folds = result["folds"]
        assert folds is not None
        for fold, received in zip(folds, batches[:-1], strict=True):
            rows = fold["training_indices"]
            np.testing.assert_array_equal(received[1], block[np.ix_(rows, rows)])
            data = fold["model"].training_data
            assert data is not None
            self.assertEqual(data["accepted_rows"], list(range(len(rows))))
            self.assertIsNone(data["sample_weights"])
        np.testing.assert_array_equal(batches[-1][1], block)
        np.testing.assert_array_equal(matrix[np.ix_(accepted, accepted)], block)
        data = result["model"].training_data
        assert data is not None
        self.assertEqual(data["accepted_rows"], [0, 1, 2, 3])
        self.assertIsNone(data["sample_weights"])
        expected = regression_metrics(result["true_measures"], result["predictions"], weights=[4.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(result["metrics"]["mse"], expected["mse"])

    def test_observation_training_and_diagnostic_vectors_are_independent(self) -> None:
        """Training weights set the fitted constant; distinct reporting weights affect only native diagnostic metrics."""
        result = cross_validate(Surrogate("linear", options={"include_intercept": False}),
                                [[1.0], [np.nan], [1.0], [1.0], [1.0]],
                                [[0.0], [999.0], [10.0], [20.0], [30.0]],
                                options={"folds": 2, "shuffle": False, "training_weights": [1.0, 999.0, 1.0, 1.0, 3.0],
                                         "diagnostic_weights": [4.0, 999.0, 1.0, 2.0, 3.0]})
        assert result["model"] is not None
        np.testing.assert_allclose(result["model"].predict([[1.0]]).mean, [[20.0]])
        data = result["model"].training_data
        assert data is not None
        np.testing.assert_array_equal(data["sample_weights"], [1.0, 1.0, 1.0, 3.0])
        expected = regression_metrics(result["true_measures"], result["predictions"], weights=[4.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(result["metrics"]["mse"], expected["mse"])

    def test_estimator_matrix_selection_keeps_literal_order_and_final_full_matrix(self) -> None:
        """A non-complement plan reorders both matrix axes; the selected final native estimator receives the full accepted block."""
        from designoptrs import Prediction, ValidationPlan, estimator_surrogate

        observed: list[tuple[FloatArray, FloatArray]] = []

        def factory() -> Surrogate:
            """Create a fresh native model with actual generalized fitting capability."""
            return Surrogate("linear", options={"include_intercept": False})

        def fit(model: Surrogate, samples: FloatArray, measures: FloatArray, weights: FloatArray | None) -> None:
            """Forward explicit ordinary fitting weights to the native model."""
            model.fit(samples, measures, weights=weights)

        def predict(model: Surrogate, samples: FloatArray, latent: bool) -> Prediction:
            """Return native predictions through the explicit arbitrary-estimator adapter."""
            return model.predict(samples, latent=latent)

        def generalized(model: Surrogate, samples: FloatArray, measures: FloatArray, matrix: FloatArray) -> None:
            """Retain exact callback order and delegate PSD validation and direct quadratic fitting to native linear GLS."""
            observed.append((measures.copy(), matrix.copy()))
            model.fit_generalized(samples, measures, matrix)
            matrix[:] = 99.0

        loss_inputs: list[tuple[FloatArray, FloatArray]] = []

        def loss(truth: FloatArray, predicted: FloatArray) -> float:
            """Observe copied native accepted-order loss inputs without adding a Python optimization algorithm."""
            loss_inputs.append((truth.copy(), predicted.copy()))
            truth[:] = 99.0
            predicted[:] = 99.0
            return 7.0

        block = np.array([[2.0, 1.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 3.0]])
        plan = ValidationPlan(4, [{"training_indices": [3, 0, 2], "validation_indices": [1]},
                                  {"training_indices": [1], "validation_indices": [3, 2, 0]}])
        adapter = estimator_surrogate(factory, fit=fit, predict=predict, generalized_fit=generalized)
        result = select_model([("matrix", adapter)], np.ones((4, 1)), [[0.0], [10.0], [20.0], [30.0]],
                              options={"plan": plan, "validation": {"training_weights": block}}, loss=loss)
        self.assertEqual(result["model_fits"], 3)
        self.assertNotIn("accepted_rows", result)
        np.testing.assert_array_equal(observed[0][0], [[30.0], [0.0], [20.0]])
        np.testing.assert_array_equal(observed[0][1], block[np.ix_([3, 0, 2], [3, 0, 2])])
        np.testing.assert_array_equal(observed[-1][1], block)
        np.testing.assert_allclose(result["model"].predict([[1.0]]).mean, [[14.0]])
        np.testing.assert_array_equal(loss_inputs[0][0], loss_inputs[0][1])
        np.testing.assert_array_equal(loss_inputs[1][0], [[0.0], [10.0], [20.0], [30.0]])

    def test_weight_preflight_and_missing_hook_do_not_call_python_factory(self) -> None:
        """Native resource/diagnostic checks and explicit unsupported matrix capability fail before Python model creation."""
        from designoptrs import CallbackSurrogate, Prediction

        created = [0]

        class NativeModel:
            """Provide a native analytical fit target for factory-work accounting."""

            def __init__(self) -> None:
                """Record every actual Python model construction."""
                created[0] += 1
                self.backend = Surrogate()

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Forward ordinary fitting to the native backend."""
                self.backend.fit(samples, measures, weights=weights)

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Return actual native fitted predictions."""
                return self.backend.predict(samples, latent=latent)

        model = CallbackSurrogate(NativeModel)
        with self.assertRaises(ValueError):
            cross_validate(model, [[0.0], [1.0]], [[0.0], [1.0]],
                           options={"folds": 2, "training_weights": np.eye(2)})
        self.assertEqual(created[0], 0)

        failure = LookupError("original generalized provider failure")

        def generalized(current: NativeModel, samples: FloatArray, measures: FloatArray, matrix: FloatArray) -> None:
            """Raise the exact generalized provider failure without changing the accepted template."""
            raise failure

        fitted = CallbackSurrogate(NativeModel, generalized_fit=generalized)
        fitted.fit([[0.0], [1.0]], [[1.0], [3.0]])
        before = fitted.predict([[0.5]]).mean
        try:
            cross_validate(fitted, [[0.0], [1.0]], [[0.0], [1.0]],
                           options={"folds": 2, "training_weights": np.eye(2)})
        except LookupError as raised:
            self.assertIs(raised, failure)
            frames: list[str] = []
            traceback = raised.__traceback__
            while traceback is not None:
                frames.append(traceback.tb_frame.f_code.co_name)
                traceback = traceback.tb_next
            self.assertIn("generalized", frames)
        else:
            self.fail("generalized validation did not restore the original Python provider error")
        np.testing.assert_allclose(fitted.predict([[0.5]]).mean, before)


if __name__ == "__main__":
    unittest.main()
