"""Protect native sample shapes, classification evidence, grids, and fixed/functional model adapters."""

from __future__ import annotations

import traceback
import unittest
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designopt_rust import (
    ContinuousVariableMapping, DesignBox, FixedVariableMapping, FunctionalCurve,
    FunctionalVariable, GridResponse, InterpolationCurve, MappingResponse,
    classification_evaluation_metrics, classification_membership_metrics,
    classification_metrics, compute_design_space_grid_value, confusion_matrix, evaluate_samples,
)

FloatArray = NDArray[np.float64]


class CoreModelWorkflows(unittest.TestCase):
    """Keep native transformations and callback ownership visible at the Python boundary."""

    def test_callable_mapping_preserves_none_empty_precedence_and_opaque_metadata(self) -> None:
        """Native source precedence preserves available empty feasibility, direct markers, and separately combined metadata."""
        from designopt_rust import CallableMapping, MappingResult, MeasureOutput

        system_marker = ["system"]
        feasibility_marker = [7]
        supplied = [True]
        separate_rows: list[FloatArray] = []

        def system(rows: FloatArray) -> MappingResult[list[str]]:
            """Return optional feasibility and mutate only copied model inputs."""
            count = len(rows)
            rows[:] = 99.0
            physical = np.empty((count, 0)) if supplied[0] else None
            return MappingResult(count, physical_feasibility=physical, metadata=system_marker)

        def feasibility(rows: FloatArray) -> MeasureOutput[list[int]]:
            """Return copied design values and opaque separate-source metadata."""
            separate_rows.append(rows.copy())
            values = rows.copy()
            rows[:] = 99.0
            return MeasureOutput(values, feasibility_marker)

        samples = np.array([[0.25], [0.75]])
        mapping = CallableMapping[list[str], list[int]](system, feasibility_function=feasibility,
                                                       default_feasibility=[np.nan])
        direct = mapping.response(samples)
        self.assertIsNone(direct.performance)
        physical = direct.physical_feasibility
        assert physical is not None
        self.assertEqual(physical.shape, (2, 0))
        self.assertIs(direct.metadata, system_marker)
        self.assertEqual(separate_rows, [])
        self.assertIsNone(mapping.last_output)
        supplied[0] = False
        combined = mapping.response(samples)
        metadata = combined.metadata
        assert isinstance(metadata, dict)
        self.assertIs(metadata["system_function_metadata"], system_marker)
        self.assertIs(metadata["physical_feasibility_function_metadata"], feasibility_marker)
        np.testing.assert_array_equal(combined.physical_feasibility, samples)
        np.testing.assert_array_equal(separate_rows[0], samples)
        bridged = mapping(samples)
        self.assertEqual(bridged.performance_measure.shape, (2, 0))
        np.testing.assert_array_equal(bridged.physical_feasibility_measure, samples)
        output = mapping.take_output()
        assert isinstance(output, dict)
        self.assertIs(output["system_function_metadata"], system_marker)
        self.assertIsNone(mapping.last_output)
        absent = MappingResult[None](2)
        self.assertIsNone(absent.performance)
        self.assertEqual(absent.to_response().performance_measure.shape, (2, 0))
        with self.assertRaises(TypeError):
            MappingResult[None](True)

    def test_surrogate_mapping_keeps_explicit_prediction_outputs_and_missing_channels(self) -> None:
        """Native predictors/defaults preserve missing channels and retain copied Prediction or opaque custom output evidence."""
        from designopt_rust import MappingPrediction, Prediction, Surrogate, SurrogateMapping

        marker = ["predictor"]

        def custom(rows: FloatArray) -> MappingPrediction[list[str]]:
            """Return explicit copied means with opaque model output, then mutate only copied query rows."""
            values = rows.copy()
            rows[:] = 99.0
            return MappingPrediction(values, marker)

        samples = np.array([[0.25], [0.75]])
        mapping = SurrogateMapping[list[str], None](performance_model=custom, default_performance=[np.nan],
                                                   default_feasibility=[])
        result = mapping.response(samples)
        np.testing.assert_array_equal(result.performance, samples)
        self.assertIsNone(result.physical_feasibility)
        metadata = result.metadata
        assert metadata is not None
        self.assertIs(metadata["performance_prediction_metadata"], marker)
        self.assertIsNone(metadata["physical_feasibility_prediction_metadata"])
        self.assertIsNone(mapping.last_output)
        mapping(samples)
        self.assertIsNotNone(mapping.take_output())
        self.assertIsNone(mapping.last_output)
        model = Surrogate()
        model.fit([[0.0], [1.0]], [[1.0], [3.0]])
        native = SurrogateMapping[Prediction, None](performance_model=model, default_feasibility=[4.0])
        prediction = native.response(samples)
        performance = prediction.performance
        assert performance is not None
        np.testing.assert_allclose(performance, 1.0 + 2.0 * samples, atol=1e-8)
        np.testing.assert_array_equal(prediction.physical_feasibility, [[4.0], [4.0]])
        evidence = prediction.metadata
        assert evidence is not None
        self.assertIsInstance(evidence["performance_prediction_metadata"], Prediction)
        self.assertIsNone(evidence["physical_feasibility_prediction_metadata"])
        missing = SurrogateMapping[None, None]().response(samples)
        self.assertIsNone(missing.performance)
        self.assertIsNone(missing.physical_feasibility)
        self.assertEqual(missing.metadata, {
            "performance_prediction_metadata": None, "physical_feasibility_prediction_metadata": None,
            "performance_prediction_skipped": None, "physical_feasibility_prediction_skipped": None,
        })

    def test_mapping_facade_callbacks_keep_original_failure_identity(self) -> None:
        """System, separate feasibility, explicit predictor, and callback-surrogate prediction errors retain their original instance."""
        from designopt_rust import CallbackSurrogate, CallableMapping, MappingPrediction, MappingResult, MeasureOutput, Prediction, SurrogateMapping

        failure = LookupError("original typed mapping callback")

        def broken_system(_rows: FloatArray) -> MappingResult[None]:
            """Raise the original system failure."""
            raise failure

        with self.assertRaises(LookupError) as system_failure:
            CallableMapping[None, None](broken_system).response([[0.0]])
        self.assertIs(system_failure.exception, failure)

        def system(rows: FloatArray) -> MappingResult[None]:
            """Leave physical feasibility unavailable so the native separate source runs."""
            return MappingResult(len(rows), performance=rows)

        def broken_feasibility(_rows: FloatArray) -> MeasureOutput[None]:
            """Raise the original separate-source failure."""
            raise failure

        with self.assertRaises(LookupError) as feasibility_failure:
            CallableMapping[None, None](system, feasibility_function=broken_feasibility).response([[0.0]])
        self.assertIs(feasibility_failure.exception, failure)

        def broken_prediction(_rows: FloatArray) -> MappingPrediction[None]:
            """Raise the original explicit predictor failure."""
            raise failure

        with self.assertRaises(LookupError) as predictor_failure:
            SurrogateMapping[None, None](performance_model=broken_prediction).response([[0.0]])
        self.assertIs(predictor_failure.exception, failure)

        class BrokenModel:
            """Fit successfully, then raise the same failure from the explicit callback prediction protocol."""

            def fit(self, samples: FloatArray, measures: FloatArray, *, weights: FloatArray | None = None) -> None:
                """Accept paired training rows for the prediction-failure fixture."""

            def predict(self, samples: FloatArray, *, latent: bool = False) -> Prediction:
                """Raise the original callback-model failure."""
                raise failure

        model = CallbackSurrogate(BrokenModel)
        model.fit([[0.0]], [[1.0]])
        with self.assertRaises(LookupError) as model_failure:
            SurrogateMapping[Prediction, None](performance_model=model).response([[0.0]])
        self.assertIs(model_failure.exception, failure)

    def test_sample_evaluation_shapes_empty_batches_and_owned_inputs(self) -> None:
        """Vector and tensor results keep their sample axis; empty per-row evaluation uses its declared trailing shape."""
        samples = np.array([[1.0, 2.0], [3.0, 4.0]])
        retained: list[FloatArray] = []

        def per_row(row: FloatArray) -> FloatArray:
            """Return a small tensor, then change only the copied design row."""
            result = np.array([[row[0], row[1]], [row[1], row[0]]])
            retained.append(row)
            row[:] = -99.0
            return result

        result = evaluate_samples(per_row, samples, mode="per-row", output_shape=(2, 2))
        self.assertEqual(result.shape, (2, 2, 2))
        np.testing.assert_array_equal(samples, [[1.0, 2.0], [3.0, 4.0]])
        for row in retained:
            row[:] = 7.0
        np.testing.assert_array_equal(result[:, 0], samples)
        empty = evaluate_samples(per_row, np.empty((0, 2)), mode="per-row", output_shape=())
        self.assertEqual(empty.shape, (0, 1))
        self.assertEqual(len(retained), 2)
        with self.assertRaises(ValueError):
            evaluate_samples(per_row, np.empty((0, 2)), mode="per-row")

        def scalar(_rows: FloatArray) -> float:
            """Return one strict real scalar for a single design."""
            return 3.0

        np.testing.assert_array_equal(evaluate_samples(scalar, [[1.0]]), [[3.0]])
        with self.assertRaises(TypeError):
            evaluate_samples(scalar, [[1.0]], output_shape=(True,))

        def boolean_scalar(_rows: FloatArray) -> np.bool_:
            """Return a Boolean scalar, which is not a real scalar response."""
            return np.bool_(True)

        with self.assertRaises(TypeError):
            evaluate_samples(boolean_scalar, [[1.0]])

    def test_evaluation_and_grid_failures_keep_original_exception_identity(self) -> None:
        """Native callback adapters restore the original Python exception rather than converting it to a native failure."""
        failure = LookupError("original evaluation failure")

        def broken_evaluation(_rows: FloatArray) -> FloatArray:
            """Raise one original sample-evaluation failure."""
            raise failure

        with self.assertRaises(LookupError) as evaluated:
            evaluate_samples(broken_evaluation, [[1.0]])
        self.assertIs(evaluated.exception, failure)

        def broken_grid(_rows: FloatArray) -> GridResponse[str]:
            """Raise the original failure from a grid callback."""
            raise failure

        with self.assertRaises(LookupError) as gridded:
            compute_design_space_grid_value(broken_grid, DesignBox([0.0], [1.0]), 2)
        self.assertIs(gridded.exception, failure)
        with self.assertRaises(TypeError):
            compute_design_space_grid_value(broken_grid, DesignBox([0.0], [1.0]), True)

    def test_trusted_surrogate_ranges_skip_before_prediction_and_keep_masks(self) -> None:
        """An unsupported design reaches no predictor; an empty range still declares the output width."""
        from designopt_rust import MappingPrediction, SurrogateMapping

        queries: list[FloatArray] = []
        marker = ["trusted prediction"]

        def predict(rows: FloatArray) -> MappingPrediction[list[str]]:
            """Predict only admitted rows and retain their copied input for inspection."""
            queries.append(rows.copy())
            if np.any((rows < 0.0) | (rows > 1.0)):
                raise ValueError("outside trusted range")
            return MappingPrediction(2.0 * rows, marker)

        trusted_range = np.array([[0.0], [1.0]])
        mapping = SurrogateMapping[list[str], None](
            performance_model=predict, performance_trusted_range=trusted_range,
        )
        trusted_range[:] = 10.0
        result = mapping.response([[0.0], [0.5], [1.0], [5.0]])
        assert result.performance is not None
        np.testing.assert_array_equal(result.performance, [[0.0], [1.0], [2.0], [np.inf]])
        np.testing.assert_array_equal(queries[0], [[0.0], [0.5], [1.0]])
        metadata = result.metadata
        assert metadata is not None
        self.assertIs(metadata["performance_prediction_metadata"], marker)
        np.testing.assert_array_equal(metadata["performance_prediction_skipped"], [False, False, False, True])
        self.assertIsNone(metadata["physical_feasibility_prediction_skipped"])
        empty = SurrogateMapping[list[str], None](
            performance_model=predict, performance_trusted_range=[[np.inf], [-np.inf]],
        ).response([[0.5]])
        self.assertEqual(queries[1].shape, (0, 1))
        assert empty.performance is not None and empty.metadata is not None
        np.testing.assert_array_equal(empty.performance, [[np.inf]])
        self.assertIsNone(empty.metadata["performance_prediction_metadata"])
        with self.assertRaises(ValueError):
            SurrogateMapping[None, None](performance_trusted_range=[[np.nan], [1.0]])

    def test_classification_masks_preserve_axes_and_undefined_ratios(self) -> None:
        """Confusion masks preserve shape; per-test membership scores retain NaN for empty populations."""
        expected = np.array([[True, False], [False, True]])
        predicted = np.array([[True, True], [False, False]])
        confusion = confusion_matrix(expected, predicted)
        self.assertEqual(confusion["sample_count"], 4)
        self.assertEqual(confusion["false_positive_count"], 1.0)
        self.assertEqual(confusion["true_positive"].shape, (2, 2))
        self.assertEqual(classification_metrics(expected, predicted)["accuracy"], 0.5)
        scores = classification_membership_metrics(
            confusion["false_positive"], confusion["false_negative"],
            confusion["true_positive"], confusion["true_negative"],
        )
        np.testing.assert_allclose(scores["accuracy"], [1.0, 0.0])
        np.testing.assert_allclose(scores["precision"], [1.0, 0.0])
        np.testing.assert_allclose(scores["balanced_accuracy"], [1.0, 0.0])
        np.testing.assert_allclose(scores["false_positive_rate"], [0.0, 1.0])
        np.testing.assert_allclose(scores["false_negative_rate"], [0.0, 1.0])
        np.testing.assert_allclose(scores["matthews_correlation"], [1.0, -1.0])
        self.assertEqual(classification_evaluation_metrics(1e200, 1e200, 1e200, 1e200)["matthews_correlation"], 0.0)
        self.assertTrue(np.isnan(classification_evaluation_metrics(0.0, 0.0, 0.0, 0.0)["accuracy"]))
        with self.assertRaises(TypeError):
            classification_metrics([[1, 0]], [[1, 0]])
        with self.assertRaises(TypeError):
            classification_evaluation_metrics(True, 0.0, 1.0, 0.0)

    def test_grid_xy_order_metadata_identity_and_copied_callback_rows(self) -> None:
        """Native grids retain flattened row correspondence, secondary absence, and opaque typed metadata identity."""
        marker = ["grid metadata"]
        retained: list[FloatArray] = []

        def response(rows: FloatArray) -> GridResponse[list[str]]:
            """Return a scalar channel and preserve a marker while mutating only copied callback rows."""
            values = (rows[:, :1] + 10.0 * rows[:, 1:2]).copy()
            retained.append(rows)
            rows[:] = -8.0
            return GridResponse(values, metadata=marker)

        record = compute_design_space_grid_value(response, DesignBox([0.0, 0.0], [1.0, 2.0]), [2, 3])
        self.assertIs(record["function_metadata"], marker)
        self.assertEqual(record["grid_shape"], [3, 2])
        self.assertEqual(record["primary_grid"].shape, (3, 2, 3))
        self.assertIsNone(record["secondary_grid"])
        np.testing.assert_array_equal(record["points_evaluated"][:2], [[0.0, 0.0], [1.0, 0.0]])
        np.testing.assert_array_equal(record["primary_grid"][..., -1], [[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]])
        retained[0][:] = 100.0
        np.testing.assert_array_equal(record["function_values"][:2], [[0.0], [1.0]])

    def test_fixed_mapping_masks_data_reduction_and_all_fixed_available_empty(self) -> None:
        """Native reduction keeps component repetitions and distinguishes unavailable data from available empty vectors."""
        mapping = FixedVariableMapping.from_mask([True, False, True, False], [5.0, 9.0])
        self.assertEqual(mapping.free_indices, [1, 3])
        np.testing.assert_array_equal(mapping.expand([[2.0, 4.0]]), [[5.0, 2.0, 9.0, 4.0]])
        lower, upper = mapping.reduce_bounds([0.0, 1.0, 0.0, 3.0], [9.0, 2.0, 9.0, 4.0])
        np.testing.assert_array_equal(lower, [1.0, 3.0])
        np.testing.assert_array_equal(upper, [2.0, 4.0])
        reduced = mapping.transform_design_data(initial_design=[5.0, 2.0, 9.0, 4.0], component_indices=[[3, 1, 3, 0], []])
        self.assertEqual(reduced["component_indices"], [[1, 0, 1], []])
        self.assertIsNone(reduced["lower_bound"])
        all_fixed = FixedVariableMapping([5.0, 9.0])
        record = all_fixed.transform_design_data(initial_design=[5.0, 9.0], lower_bound=[])
        self.assertIsNone(record["lower_bound"])
        initial = record["initial_design"]
        assert initial is not None
        self.assertEqual(initial.shape, (0,))
        np.testing.assert_array_equal(all_fixed.expand(np.empty((2, 0))), [[5.0, 9.0], [5.0, 9.0]])
        with self.assertRaises(TypeError):
            FixedVariableMapping([True, None])
        with self.assertRaises(TypeError):
            FixedVariableMapping.from_mask([1, 0], [5.0])

    def test_functional_setup_replaces_fixed_nodes_before_expansion(self) -> None:
        """Native setup removes prescribed nodes and expands bounds, initial values, and component groups consistently."""
        setup = ContinuousVariableMapping.from_design_spaces(
            [[0.0, 0.0], [1.0, 2.0]], [[-1.0, -2.0], [1.0, 2.0]], [0.5, 1.0],
            options={"number_of_free_interpolation_nodes": [3, 1], "fixed_point_locations": [[0.0, np.nan]],
                     "fixed_point_values": [[7.0, np.nan]], "component_indices": [[1, 0, 1], []],
                     "interpolation_method": "linear"},
        )
        mapping = setup["mapping"]
        self.assertEqual(mapping.n_discrete_values, 3)
        np.testing.assert_array_equal(setup["initial_design"], [0.5, 0.5, 1.0])
        self.assertEqual(setup["component_indices"], [[2, 0, 1, 2], []])
        curves = mapping.build_functions([[0.0, 1.0, 2.0]])
        np.testing.assert_allclose(curves[0][0]([0.0, 0.5, 1.0]), [7.0, 0.0, 1.0])
        np.testing.assert_allclose(curves[0][1]([-10.0, 10.0]), [2.0, 2.0])

    def test_custom_functional_factory_curve_and_model_failures_keep_identity(self) -> None:
        """Custom rules own their copies and preserve original factory, curve, and system exceptions across later successful calls."""
        retained: list[FloatArray] = []
        failure = LookupError("functional callback identity")
        stage = [""]

        def factory(locations: FloatArray, values: FloatArray) -> Callable[[FloatArray], ArrayLike]:
            """Own a constant custom rule and change only copied support arrays."""
            if stage[0] == "factory":
                raise failure
            value = float(values[0])
            retained.extend((locations, values))
            locations[:] = -99.0
            values[:] = -99.0

            def curve(queries: FloatArray) -> FloatArray:
                """Return a constant custom array or the same failure instance."""
                if stage[0] == "curve":
                    raise failure
                result = np.full(queries.shape, value)
                retained.append(queries)
                queries[...] = -99.0
                return result

            return curve

        def system(functions: list[list[InterpolationCurve | FunctionalCurve]]) -> MappingResponse:
            """Evaluate generated custom curves or raise the original system failure."""
            if stage[0] == "system":
                raise failure
            return MappingResponse([[float(row[0]([0.25])[0])] for row in functions])

        samples = np.array([[2.0], [3.0]])
        mapping = ContinuousVariableMapping([FunctionalVariable([0.5])], mapping=system, interpolator_factory=factory)
        np.testing.assert_array_equal(mapping(samples).performance_measure, samples)
        np.testing.assert_array_equal(samples, [[2.0], [3.0]])
        for operation in ("factory", "curve", "system"):
            stage[0] = operation
            try:
                mapping(samples)
            except LookupError as raised:
                self.assertIs(raised, failure)
                self.assertIn(operation, [frame.name for frame in traceback.extract_tb(raised.__traceback__)])
            else:
                self.fail(f"{operation} must preserve the original exception")
            stage[0] = ""
            np.testing.assert_array_equal(mapping(samples).performance_measure, samples)
        curves = mapping.build_functions(samples)
        retained[0][:] = 100.0
        query = np.array([[1.0, 2.0]])
        np.testing.assert_array_equal(curves[0][0](query), [[2.0, 2.0]])
        np.testing.assert_array_equal(query, [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            mapping.set_method("linear")


if __name__ == "__main__":
    unittest.main()
