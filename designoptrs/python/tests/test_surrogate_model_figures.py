"""Check that the surrogate section, learning-progress, cross-validation, and classifier figures reach the native views."""

import unittest
from xml.etree import ElementTree

import numpy as np

from designoptrs import (
    DesignBox, Prediction, Scene3d, SvgPlot, Surrogate, classifier_training_scene, classifier_training_svg,
    cross_validate, cross_validation_svg, surrogate_sections_svg, surrogate_validation_svg,
    top_down_iteration_progress_svg,
)
from designoptrs.contracts import FloatArray, ProgressFigure, ProgressHistory, ProgressPredictor, SectionPrediction

SVG = "{http://www.w3.org/2000/svg}svg"
DESIGNS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.25], [0.25, 0.75]])
MEASURES = (DESIGNS[:, 0] + 2.0 * DESIGNS[:, 1]).reshape(-1, 1)


def assert_svg(case: unittest.TestCase, plot: SvgPlot) -> None:
    """Assert that a figure is one parsable SVG document."""
    case.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)


def plane(designs: FloatArray) -> FloatArray:
    """Return the exact plane x1 + 2 x2 as one measure column."""
    return (designs[:, 0] + 2.0 * designs[:, 1]).reshape(-1, 1)


class SurrogateSectionBehavior(unittest.TestCase):
    """Keep the prediction callable protocol of the section figure explicit."""

    def test_sections_call_predict_once_per_variable_and_keep_its_errors(self) -> None:
        """`surrogate_sections_svg` calls `predict` once per variable, accepts both reply forms, and keeps its errors."""
        rows: list[int] = []

        def as_mapping(query: FloatArray) -> SectionPrediction:
            """Record the query size and return the plane with a constant deviation."""
            rows.append(len(query))
            return {"mean": plane(query), "standard_deviation": np.full((len(query), 1), 0.1),
                "includes_observation_noise": False}

        plot = surrogate_sections_svg(DESIGNS, MEASURES, as_mapping, options={"interpolation_points": 7})
        assert_svg(self, plot)
        self.assertEqual(rows, [7, 7])
        self.assertEqual((plot.plotted, plot.skipped), (2 * len(DESIGNS), 0))
        self.assertIn("band excludes observation noise", plot.svg)
        prediction = surrogate_sections_svg(DESIGNS, MEASURES,
            lambda query: Prediction(plane(query), np.full((len(query), 1), 0.1), "response"),
            options={"variable_indices": [1]})
        self.assertIn("band includes observation noise", prediction.svg)
        with self.assertRaisesRegex(TypeError, "predict must return a Prediction or a mapping"):
            surrogate_sections_svg(DESIGNS, MEASURES, lambda query: plane(query))
        with self.assertRaisesRegex(RuntimeError, "section predictions must be finite"):
            surrogate_sections_svg(DESIGNS, MEASURES, lambda query: {"mean": plane(query).ravel()})
        failure = KeyError("model is not fitted")

        def failing(query: FloatArray) -> SectionPrediction:
            """Raise one known exception for every query."""
            raise failure

        with self.assertRaises(KeyError) as caught:
            surrogate_sections_svg(DESIGNS, MEASURES, failing)
        self.assertIs(caught.exception, failure)
        with self.assertRaisesRegex(TypeError, "predict must be callable"):
            surrogate_sections_svg(DESIGNS, MEASURES, None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown section plot option: points"):
            surrogate_sections_svg(DESIGNS, MEASURES, as_mapping, options={"points": 7})  # type: ignore[typeddict-unknown-key]


class TopDownProgressBehavior(unittest.TestCase):
    """Keep the round mappings and the snapshot callables of the learning-progress figures explicit."""

    def test_progress_figures_follow_rounds_and_snapshots(self) -> None:
        """`top_down_iteration_progress_svg` draws a model only for a round with a snapshot and keeps callable errors."""
        calls: list[int] = []

        def mean(query: FloatArray) -> FloatArray:
            """Record the batch size and return the plane."""
            calls.append(len(query))
            return plane(query)

        def history(predict: ProgressPredictor) -> ProgressHistory:
            """Return two rounds: one with a snapshot that uses `predict`, one without."""
            return {"design_space": DesignBox([0.0, 0.0], [1.0, 1.0]), "lower_limits": [-np.inf], "upper_limits": [1.5],
                "initial_designs": DESIGNS[:4],
                "rounds": [{"iteration": 1, "selected_designs": DESIGNS[4:5],
                    "snapshot": {"training_designs": DESIGNS[:4], "training_measures": MEASURES[:4], "predict": predict}},
                    {"iteration": 2, "selected_designs": DESIGNS[5:], "snapshot": None}]}  # type: ignore[typeddict-item]

        figures: list[ProgressFigure] = top_down_iteration_progress_svg(history(mean),
            options={"interpolation_points": 6, "prediction_batch_size": 20})
        self.assertEqual([(f["iteration"], f["measure_index"], f["model_available"]) for f in figures],
            [(1, 0, True), (2, 0, False)])
        for figure in figures:
            assert_svg(self, figure["plot"])
        self.assertEqual(calls, [20, 16])
        with self.assertRaisesRegex(RuntimeError, "progress predictions must be finite"):
            top_down_iteration_progress_svg(history(lambda query: plane(query).ravel()))
        failure = KeyError("snapshot model was released")

        def failing(query: FloatArray) -> FloatArray:
            """Raise one known exception for every batch."""
            raise failure

        with self.assertRaises(KeyError) as caught:
            top_down_iteration_progress_svg(history(failing))
        self.assertIs(caught.exception, failure)
        with self.assertRaisesRegex(ValueError, "plot_domain must be training or design_space"):
            top_down_iteration_progress_svg(history(mean), options={"plot_domain": "design space"})  # type: ignore[typeddict-item]


class SuppliedSurrogateResultBehavior(unittest.TestCase):
    """Keep the cross-validation and classifier training figures faithful to the supplied results."""

    def test_cross_validation_reads_the_fields_of_a_cross_validate_result(self) -> None:
        """`cross_validation_svg` reads a cross-validation result unchanged and counts every drawn marker."""
        steps = np.linspace(0.0, 1.0, 9)
        samples = np.column_stack([steps, steps[::-1] ** 2])
        result = cross_validate(Surrogate("linear"), samples, plane(samples), options={"folds": 3})
        args = (result["true_measures"], result["predictions"], result["fold_index"], result["metrics"],
            result["fold_metrics"])
        plot = cross_validation_svg(*args, options={"panels": "per-fold", "show_residuals": True})
        assert_svg(self, plot)
        self.assertEqual((plot.plotted, plot.skipped), (18, 0))
        predictions = result["predictions"].copy()
        predictions[0, 0] = np.nan
        pooled = cross_validation_svg(result["true_measures"], predictions, result["fold_index"],
            {"r_squared": [0.5], "rmse": [0.1]}, [None, None, None])
        self.assertEqual((pooled.plotted, pooled.skipped), (8, 1))
        with self.assertRaisesRegex(ValueError, "panels must be pooled or per-fold"):
            cross_validation_svg(*args, options={"panels": "perfold"})  # type: ignore[typeddict-item]

    def test_classifier_training_figures_split_labels_by_positive_class(self) -> None:
        """The classifier training figure and scene split the three label kinds by the positive class."""
        numeric = classifier_training_svg(DESIGNS, np.array([-1, 1, -1, 1, 1, -1]), support_vectors=DESIGNS[:1])
        assert_svg(self, numeric)
        self.assertIn("accepted (label: 1)", numeric.svg)
        self.assertEqual(numeric.plotted, len(DESIGNS))
        text = classifier_training_svg(DESIGNS, ["good", "bad", "good", "bad", "good", "good"], positive_class="bad")
        self.assertIn("accepted (label: bad)", text.svg)
        points = np.column_stack([DESIGNS, DESIGNS[:, 0]])
        scene = classifier_training_scene(points, np.array([True, False, True, False, True, True]),
            support_vectors=points[:2])
        self.assertIsInstance(scene, Scene3d)
        self.assertEqual(len(scene.definition["points"]), 2 + len(points))
        with self.assertRaisesRegex(TypeError, "positive_class must have the type of the labels"):
            classifier_training_svg(DESIGNS, np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0]), positive_class=True)
        with self.assertRaisesRegex(ValueError, "positive_class must equal one of the training labels"):
            classifier_training_svg(DESIGNS, np.array([0, 1, 0, 1, 1, 0]), positive_class=2)
        with self.assertRaisesRegex(TypeError, "labels must be Boolean, numeric, or text"):
            classifier_training_svg(DESIGNS, np.array([1 + 1j] * 6))

    def test_validation_figure_takes_two_panels_and_draws_both_views(self) -> None:
        """`surrogate_validation_svg` draws the identity and residual views with one panel option each."""
        observed = np.array([0.0, 1.0, 2.0, 3.0])
        predicted = np.array([0.1, 0.9, 2.2, 2.9])
        plot = surrogate_validation_svg(observed, predicted, standard_deviation=np.full(4, 0.2),
            title="Validation", panels=[{"title": "Identity"}, {"title": "Residual"}],
            axes=[None, {"y_label": "residual (N)"}])
        assert_svg(self, plot)
        for text in ("Validation", "Identity", "Residual", "residual (N)"):
            self.assertIn(text, plot.svg)
        self.assertEqual((plot.plotted, plot.skipped), (8, 0))
        with self.assertRaisesRegex(ValueError, "panels must hold two entries"):
            surrogate_validation_svg(observed, predicted, panels=[None])

    def test_description_names_the_result_without_changing_the_drawing(self) -> None:
        """`SvgPlot.with_description` adds a referenced description and keeps the counts."""
        plot = surrogate_validation_svg(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        described = plot.with_description(description="Two exact predictions.")
        self.assertIn('aria-describedby', described.svg)
        self.assertIn("Two exact predictions.</desc>", described.svg)
        self.assertEqual((described.plotted, described.skipped), (plot.plotted, plot.skipped))
        with self.assertRaisesRegex(ValueError, "already has a description"):
            described.with_description(description="Again.")


if __name__ == "__main__":
    unittest.main()
