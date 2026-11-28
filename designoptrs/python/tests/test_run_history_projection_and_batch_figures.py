"""Check that the SSO run-history, region-evolution, box, projection, and batch figures reach the native views."""

import json
import re
import unittest
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    BatchMeasureScale, DesignBox, LineOptions, MarkerOptions, NamedPlot, ProjectionStyle, XRayDomain, XRaySampleData,
    XRaySession, batch_comparison_svgs, batch_measure_scale_relative, batch_sensitivity_svg, box_scene,
    candidate_slice, component_evolution_scene, component_evolution_svg, export_component, identifier, projection_svg,
    sso_comparison_views, sso_metric_views,
)
from designoptrs.contracts import (
    BatchFigureRun, EvolutionPanel, FloatArray, LegendOptions, ProjectionData, SensitivityPoint, SsoRunHistory,
    TextOptions,
)

SVG = "{http://www.w3.org/2000/svg}svg"


def svg_width(text: str) -> float:
    """Return the width attribute of the root element of one SVG document."""
    return float(ElementTree.fromstring(text).attrib["width"])


def box_history(measures: list[float], evaluations: list[int]) -> SsoRunHistory:
    """Return a box run history of len(measures) exploration iterations with one sample count per iteration."""
    n = len(measures)
    return {
        "kind": "box",
        "phase": ["exploration"] * n,
        "evaluations": [evaluations[0]] + [b - a for a, b in zip(evaluations, evaluations[1:])],
        "cumulative_evaluations": evaluations,
        "purity": np.linspace(0.5, 1.0, n),
        "measure_before_trim": measures,
        "measure_after_trim": [0.8 * value for value in measures],
        "growth_rate": [0.1] * n,
        "cumulative_time": np.arange(1.0, n + 1.0),
    }


def component_history(measures: list[float]) -> SsoRunHistory:
    """Return a component run history with one exploration and one consolidation iteration per pair of measures."""
    n = len(measures)
    return {
        "kind": "component",
        "phase": ["exploration"] * (n - 1) + ["consolidation"],
        "evaluations": [10] * n,
        "cumulative_evaluations": [10 * (k + 1) for k in range(n)],
        "purity": [0.8] * n,
        "measure_before_trim": measures,
        "measure_after_trim": measures,
        "growth_rate": [0.2] * (n - 1) + [float("nan")],
        "cumulative_time": [float(k + 1) for k in range(n)],
    }


class RunHistoryViewBehavior(unittest.TestCase):
    """Keep the SSO run-history views truthful about the recorded evidence of each run."""

    def test_single_run_views_follow_the_recorded_evidence(self) -> None:
        """Protect `sso_metric_views` and its `SsoRunHistory` reader.

        The views come back as `NamedPlot` records in the native order; a recorded `box_bounds` adds `IntervalBounds`,
        None keeps an optional series unrecorded, a NaN measure is counted as skipped, and an unknown key, an unknown
        stage, a component field on a box history, and a target given to a run without adaptation raise ValueError.
        """
        history = box_history([1.0, float("nan"), 3.0], [10, 20, 30])
        history["normalized_measure"] = None
        history["stage_times"] = {"generate": [0.1, 0.1, 0.2], "trim": [0.2, 0.3, 0.1]}
        views = sso_metric_views(history, options={"column": "single"})
        names = [view["name"] for view in views]
        self.assertEqual(names[0], "TotalMeasure")
        self.assertNotIn("IntervalBounds", names)
        self.assertIn("TimeElapsed", names)
        self.assertEqual(set(views[0]), set(NamedPlot.__annotations__))
        self.assertEqual(ElementTree.fromstring(views[0]["plot"].svg).tag, SVG)
        self.assertEqual(svg_width(views[0]["plot"].svg), 453.0)
        self.assertGreater(views[0]["plot"].skipped, 0)
        bounds = np.array([[0.1, 0.2], [0.1, 0.2], [0.2, 0.3]])
        history["box_bounds"] = {"lower_before": bounds, "upper_before": bounds + 0.5,
                                 "lower_after": bounds + 0.1, "upper_after": bounds + 0.4}
        self.assertIn("IntervalBounds", [view["name"] for view in sso_metric_views(history)])
        self.assertEqual(sso_metric_views({}), [])
        with self.assertRaisesRegex(ValueError, "unknown plotting field: measure"):
            sso_metric_views({"measure": [1.0]})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "SSO stage must be one of .*; got 'sampling'"):
            sso_metric_views({**history, "stage_times": {"sampling": [0.1, 0.1, 0.1]}})  # type: ignore[dict-item]
        with self.assertRaisesRegex(ValueError, "padding_ratio applies only to component histories"):
            sso_metric_views({**history, "padding_ratio": [0.1, 0.1, 0.1]})
        with self.assertRaisesRegex(ValueError, "does not adapt its growth rate"):
            sso_metric_views({**history, "growth_target": "not-adapted"}, options={"target_accepted_fraction": 0.5})
        with self.assertRaisesRegex(ValueError, "unknown SSO metric option: width"):
            sso_metric_views(history, options={"width": 640})  # type: ignore[typeddict-unknown-key]

    def test_comparison_views_keep_one_style_per_run(self) -> None:
        """Protect `sso_comparison_views` and its run style keys.

        A box run and a component run give the shared views with `ComparisonFinal` last, a marker name and a dash
        pattern reach the native style, and a history of the wrong kind and an unknown marker name raise ValueError.
        """
        box_run = {"history": box_history([1.0, 2.0, 3.0], [10, 20, 30]), "label": "box", "marker": "triangle-up",
                   "line_dash": [2.0, 1.0]}
        component_run = {"history": component_history([0.5, 1.5, 2.0]), "color": [0x22, 0x88, 0x33]}
        views = sso_comparison_views([box_run], [component_run])  # type: ignore[list-item]
        names = [view["name"] for view in views]
        self.assertEqual(names[0], "Measure")
        self.assertEqual(names[-1], "ComparisonFinal")
        default_style = sso_comparison_views([{"history": box_run["history"]}], [component_run])  # type: ignore[list-item]
        self.assertNotEqual(views[0]["plot"].svg, default_style[0]["plot"].svg)
        with self.assertRaisesRegex(ValueError, "box_runs must hold box histories"):
            sso_comparison_views([component_run], [])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "marker must be one of dot, circle"):
            sso_comparison_views([{**box_run, "marker": "o"}], [])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "at least one box or component result"):
            sso_comparison_views([], [])


class RegionAndBoxFigureBehavior(unittest.TestCase):
    """Keep supplied region states, sample classes, and box geometry explicit in the evolution and box figures."""

    @staticmethod
    def inside_ball(samples: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
        """Return membership and signed score of the ball of radius 0.4 around the center of the unit cube."""
        score = np.linalg.norm(samples - 0.5, axis=1) - 0.4
        return score <= 0.0, score

    def test_evolution_figures_draw_supplied_regions_and_classes(self) -> None:
        """Protect `component_evolution_svg`, `component_evolution_scene`, and the panel, region, and legend readers.

        A two-coordinate panel counts its finite sample rows and skips a NaN row, the legend names the supplied
        classes, a three-coordinate panel becomes a scene with the panel limits and title, and a wrong coordinate
        count and an unknown sample class raise ValueError. The 3D ball slice reports `closed_surface`, and its
        figure reports the culled back faces in `hidden_back_faces` (regression: diagnostics missing from Python).
        """
        plane = DesignBox([0.0, 0.0], [1.0, 1.0])
        disk = candidate_slice(plane, plane, [0, 1], [np.nan, np.nan], self.inside_ball, step_size=0.25)
        panel: EvolutionPanel = {
            "title": "component 1, iteration 2", "axis_labels": ["x1", "x2"], "limits": [[0.0, 1.0], [0.0, 1.0]],
            "regions": [{"state": "grown", "slice": disk}, {"state": "trimmed", "slice": disk,
                                                           "style": {"fill_alpha": 0.5}}],
            "sample_points": [[0.5, 0.5], [0.9, 0.9], [np.nan, 0.1]],
            "sample_classes": ["acceptable", "outside-trimmed", "acceptable"],
            "sample_colors": [[0x22, 0x88, 0x33], [0xEE, 0x66, 0x77], [0x22, 0x88, 0x33]],
            "point_size": 20.0, "phase": "exploration", "first_iteration": False,
        }
        plot = component_evolution_svg(panel, legend={"show": True, "title": "acceptable: every requirement"})
        self.assertEqual((plot.plotted, plot.skipped), (2, 1))
        self.assertIn("acceptable sample", plot.svg)
        self.assertNotIn("acceptable sample", component_evolution_svg(panel).svg)
        with self.assertRaisesRegex(ValueError, "use component_evolution_svg"):
            component_evolution_scene(panel)
        with self.assertRaisesRegex(ValueError, "sample class must be acceptable"):
            component_evolution_svg({**panel, "sample_classes": ["good", "bad", "good"]})  # type: ignore[list-item]
        cube = DesignBox([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        ball = candidate_slice(cube, cube, [0, 1, 2], [np.nan] * 3, self.inside_ball, step_size=0.25)
        self.assertTrue(ball.closed_surface and 0 < ball.svg().hidden_back_faces < len(ball.faces))
        solid: EvolutionPanel = {"title": "component 0", "axis_labels": ["x1", "x2", "x3"],
                                 "limits": [[0.0, 1.0], [0.0, 2.0], [0.0, 1.0]],
                                 "regions": [{"state": "trimmed", "slice": ball}],
                                 "point_size": 20.0, "phase": "consolidation", "first_iteration": True}
        scene = component_evolution_scene(solid, legend={"show": True})
        definition = scene.definition
        self.assertEqual(definition["axis_limits"], [[0.0, 1.0], [0.0, 2.0], [0.0, 1.0]])
        self.assertEqual(definition["title"], "component 0")
        self.assertEqual(len(definition["triangles"]), len(ball.faces))
        self.assertIn("no region before the first iteration", [entry["label"] for entry in definition["legend"]])
        with self.assertRaisesRegex(ValueError, "use component_evolution_scene"):
            component_evolution_svg(solid)

    def test_box_scene_builds_edges_and_optional_faces(self) -> None:
        """Protect `box_scene` and its style keys.

        A box gives twelve edges in the default blue, an opacity above zero adds two triangles per face, the selected
        coordinates set the corners, and an unknown style key and repeated coordinates raise ValueError.
        """
        edges = box_scene([0.0, 0.0, 0.0, 5.0], [1.0, 2.0, 3.0, 6.0]).definition
        self.assertEqual((len(edges["lines"]), len(edges["triangles"])), (12, 0))
        self.assertEqual(edges["lines"][0]["width"], 2.0)
        faces = box_scene([0.0, 0.0, 0.0, 5.0], [1.0, 2.0, 3.0, 6.0], dimensions=[3, 0, 1],
                          style={"alpha": 0.3, "color": [0xAA, 0x33, 0x77]}).definition
        self.assertEqual(len(faces["triangles"]), 12)
        self.assertEqual({tuple(line["color"]) for line in faces["lines"]}, {(0xAA, 0x33, 0x77)})
        corners = {tuple(point) for line in faces["lines"] for point in line["points"]}
        self.assertIn((6.0, 1.0, 2.0), corners)
        with self.assertRaisesRegex(ValueError, "unknown box scene option: width"):
            box_scene([0.0] * 3, [1.0] * 3, style={"width": 2.0})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "dimensions must contain unique"):
            box_scene([0.0] * 3, [1.0] * 3, dimensions=[0, 0, 1])


def projection_data() -> ProjectionData:
    """Return one projection pair with a valid row, a bad row, a rejected row, and an infeasible row."""
    return {
        "points": [[0.2, 0.2], [0.8, 0.8], [0.5, 0.9], [0.1, 0.9]],
        "is_good": [True, False, False, True],
        "is_physically_feasible": [True, True, True, False],
        "model_rejected": [False, False, True, False],
        "violated_requirement": [None, 0, None, None],
        "design_lower": [0.0, 0.0], "design_upper": [1.0, 1.0],
        "box_lower": [0.1, 0.1], "box_upper": [0.6, 0.6],
        "physical_feasibility_required": True,
    }


class ProjectionStyleBehavior(unittest.TestCase):
    """Keep the projection style records complete, in points, and checked before drawing."""

    def test_projection_style_sizes_are_points_and_override_the_plot_options(self) -> None:
        """Protect `projection_svg` and the `ProjectionStyle`, `MarkerOptions`, `LineOptions`, `TextOptions`, and
        `LegendOptions` readers.

        A guide width of 1.8 points draws 2.50 pixels, a legend size of 18 points draws 25 pixels in place of the plot
        option size, an empty marker label drops the legend entry, None keeps a layer default, and unknown keys and an
        unknown marker name raise ValueError.
        """
        default = projection_svg(projection_data())
        self.assertEqual((default.plotted, default.skipped), (4, 0))
        self.assertIn("valid design (1)", default.svg)
        interval: LineOptions = {"width": 1.8, "color": None}
        legend: LegendOptions = {"font_size": 18.0}
        text: TextOptions = {"font_size": None}
        style: ProjectionStyle = {"interval_options": interval, "legend_options": legend, "axis_label_options": text,
                                  "valid_options": {"label": "", "shape": "square", "edge_width": None}}
        styled = projection_svg(projection_data(), style=style, options={"legend_font_size": 10.0})
        self.assertIn('stroke-width="2.50"', styled.svg)
        self.assertRegex(styled.svg, r'font-size="25(\.0+)?"')
        self.assertNotIn("valid design (1)", styled.svg)
        with self.assertRaisesRegex(ValueError, "unknown projection style option: marker"):
            projection_svg(projection_data(), style={"marker": "o"})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "unknown line option: linewidth"):
            projection_svg(projection_data(), style={"box_options": {"linewidth": 2.0}})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "marker must be one of"):
            projection_svg(projection_data(), style={"bad_options": {"shape": "x"}})  # type: ignore[typeddict-item]
        with self.assertRaisesRegex(ValueError, "unknown plotting field: labels"):
            projection_svg({**projection_data(), "labels": []})  # type: ignore[typeddict-unknown-key]

    def test_session_projection_style_round_trips_into_the_styled_projection(self) -> None:
        """Protect `XRaySession.projection_style` and `XRaySession.projection_svg_with_style`.

        The style holds every field with None for unset overrides, the display line width reaches the guides in
        points, the returned style draws the same figure when passed back, a stale session raises RuntimeError, and a
        window-only display option raises ValueError.
        """
        session = XRaySession(styled_domain({"plot_options_intervals": {"linewidth": 2.88}}))
        style = session.projection_style()
        self.assertEqual(set(style), set(ProjectionStyle.__annotations__))
        self.assertEqual(set(style["valid_options"]), set(MarkerOptions.__annotations__))
        self.assertEqual(set(style["box_options"]), set(LineOptions.__annotations__))
        self.assertEqual(set(style["axis_label_options"]), set(TextOptions.__annotations__))
        self.assertEqual(set(style["legend_options"]), set(LegendOptions.__annotations__))
        self.assertIsInstance(style["rejected_color"], list)
        self.assertEqual(style["interval_options"]["width"], 2.88)
        self.assertIsNone(style["valid_options"]["shape"])
        self.assertIsNone(style["axes_labels"])
        with self.assertRaises(RuntimeError):
            session.projection_svg_with_style(0, style)
        session.commit(session.compute_projections(seed=7))
        plot = session.projection_svg_with_style(0, style, options={"width": 480, "height": 360})
        self.assertIn('stroke-width="4.00"', plot.svg)
        self.assertEqual(plot.svg, session.projection_svg_with_style(0, json.loads(json.dumps(style)),
                                                                     options={"width": 480, "height": 360}).svg)
        self.assertNotIn('stroke-width="4.00"', session.projection_svg_with_style(0, {}).svg)
        with self.assertRaisesRegex(ValueError, "projection index outside"):
            session.projection_svg_with_style(9, style)
        with self.assertRaisesRegex(ValueError, "patch_alpha styles the native window only"):
            XRaySession(styled_domain({"patch_alpha": 0.5})).projection_style()


def styled_domain(display: dict[str, dict[str, float] | float]) -> XRayDomain:
    """Return a stored two-variable domain whose configuration holds the given display options."""
    bounds = DesignBox([0.0, 0.0], [1.0, 1.0])
    template = XRayDomain(bounds, bounds, ["response"], physical_quantities=["physical"])
    configuration = json.loads(template.configuration_json)
    configuration["display"] = display
    data = XRaySampleData(
        [[0.0, 0.0], [0.4, 0.4], [1.0, 1.0], [0.7, 0.7]],
        [[-1.0], [1.0], [-1.0], [-1.0]],
        physical_measures=[[-1.0], [-1.0], [-1.0], [1.0]],
    )
    return XRayDomain.from_samples(data, json.dumps(configuration))


class BatchFigureBehavior(unittest.TestCase):
    """Keep the batch figures, their measure scale, and the case-ID rules equal to the native records."""

    def test_batch_comparison_and_sensitivity_views_draw_the_supplied_runs(self) -> None:
        """Protect `batch_comparison_svgs`, `batch_sensitivity_svg`, and `batch_measure_scale_relative`.

        Runs with distinct totals give the evaluation, cost, and final views, equal totals drop the cost view, the
        relative scale holds every `BatchMeasureScale` field and draws its guide name, a sensitivity view counts a NaN
        point as skipped, and an unknown value source and an unknown scale key raise ValueError.
        """
        runs: list[BatchFigureRun] = [
            {"id": "ref", "family": "ref", "history": box_history([1.0, 2.0], [10, 20]), "is_reference": True},
            {"id": "c^2", "family": "ref", "history": box_history([1.5, 2.5], [10, 40]), "is_reference": False},
        ]
        names = [view["name"] for view in batch_comparison_svgs(runs)]
        self.assertEqual(names, ["PerformanceComparison-Evaluations", "PerformanceComparison-Cost",
                                 "PerformanceComparisonFinal"])
        equal = [{**run, "history": box_history([1.0, 2.0], [10, 20])} for run in runs]
        self.assertNotIn("PerformanceComparison-Cost",
                         [view["name"] for view in batch_comparison_svgs(equal)])  # type: ignore[arg-type]
        self.assertEqual(batch_comparison_svgs([]), [])
        scale = batch_measure_scale_relative(2.0, "given box measure")
        self.assertEqual(set(scale), set(BatchMeasureScale.__annotations__))
        self.assertEqual(scale["normalization"], 2.0)
        self.assertEqual(scale["measure_reference"], (1.0, "V = V_box"))
        relative = batch_comparison_svgs(runs, box_run=box_history([2.0, 2.0], [10, 20]), scale=scale,
                                         options={"column": "single"})
        self.assertIn("V = V_box", relative[1]["plot"].svg)
        self.assertEqual(svg_width(relative[1]["plot"].svg), 453.0)
        with self.assertRaisesRegex(ValueError, "unknown batch measure scale option: label"):
            batch_comparison_svgs(runs, scale={"label": "V"})  # type: ignore[typeddict-unknown-key]

        def point(value: float, measure: float) -> SensitivityPoint:
            """Return the last values of one run with the given option value and last measure."""
            return {"option_value": value, "measure": measure, "evaluations": 40.0, "purity": 1.0}

        view = {"option_name": "growth_rate", "reference_id": "ref", "value_source": "declared",
                "reference": point(0.1, 1.0), "individual": [point(0.1, 1.0), point(0.2, float("nan"))],
                "others": [{**point(0.3, 2.0), "started_rate": None}]}
        plot = batch_sensitivity_svg(view)  # type: ignore[arg-type]
        self.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)
        self.assertGreater(plot.skipped, 0)
        with self.assertRaisesRegex(ValueError, "value_source must be executed or declared"):
            batch_sensitivity_svg({**view, "value_source": "run"})  # type: ignore[arg-type]

    def test_case_ids_become_portable_folder_names_and_typed_figure_text(self) -> None:
        """Protect `export_component` and `identifier`.

        A dot is percent-encoded, an empty name and a Windows device name get their marker prefixes, a long name keeps
        a 180-character limit with its digest, a control character becomes a question mark, and a power keeps its
        caret through a word joiner.
        """
        self.assertEqual(export_component("a.b"), "a%2Eb")
        self.assertEqual(export_component(""), "%45")
        self.assertEqual(export_component("con"), "%52con")
        long_name = export_component("x" * 200)
        self.assertTrue(long_name.startswith("%54" + "x" * 100 + "-"))
        self.assertRegex(long_name[104:], re.compile(r"^[0-9a-f]{64}$"))
        self.assertEqual(identifier("case\t1"), "case?1")
        self.assertEqual(identifier("c^2"), "c^⁠2")
        self.assertEqual(identifier("plain"), "plain")


if __name__ == "__main__":
    unittest.main()
