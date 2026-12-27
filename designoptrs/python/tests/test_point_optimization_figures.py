"""Check that the point-optimization figures, landscapes, and frame writers reach the native views."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from designoptrs import (
    POPULATION_MATRIX_VARIABLES, DesignBox, LandscapeGrid, SvgPlot, check_landscape_budget,
    constraint_progress_svg, design_limits, design_variable_summaries_svg, gradient_progress_svg,
    limited_memory_bfgs, line_search_curve_step_sizes, line_search_progress_svg, objective_landscape,
    objective_progress_pairs, objective_progress_svg, pareto_archive_svg,
    point_optimization_results_svg, population_matrix_pairs, population_progress_svg,
    scalarized_objectives_svg, strong_wolfe_search, wolfe_conditions_svg, write_frame_sequence, write_gif,
)
from designoptrs.contracts import (
    ConstraintRecord, ConstraintSlice, FloatArray, GradientStep, LineSearchTrial, PopulationFrame,
)

SVG = "{http://www.w3.org/2000/svg}svg"
LOWER = np.array([-2.0, -2.0])
UPPER = np.array([2.0, 2.0])
PATH = np.array([[1.5, 1.5], [1.0, 0.5], [0.25, 0.25]])


def sphere(designs: FloatArray) -> FloatArray:
    """Return the squared distance of each design row from the origin, a smooth test landscape."""
    return np.sum(np.asarray(designs) ** 2, axis=1)


def assert_svg(case: unittest.TestCase, plot: SvgPlot) -> None:
    """Assert that a figure is one parsable SVG document."""
    case.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)


class PointOptimizationFigureBehavior(unittest.TestCase):
    """Keep run evidence, unavailable values, and frame counts explicit across the new figures."""

    def test_wolfe_figure_reads_scalar_and_solver_trials_without_new_probes(self) -> None:
        """A missing trace or mismatched acceptance test cannot support a Wolfe figure."""
        calls = 0

        def objective(point: FloatArray) -> float:
            nonlocal calls
            calls += 1
            return float(point[0] ** 2)

        def gradient(point: FloatArray) -> FloatArray:
            nonlocal calls
            calls += 1
            return np.array([2.0 * point[0]])

        search = strong_wolfe_search(objective, [1.0], [-1.0], 2.0, trial_gradient=gradient)
        run = limited_memory_bfgs(objective, [1.0], DesignBox([-2.0], [2.0]), gradient=gradient,
            options={"line_search": {"kind": "approximate-wolfe-search"}})
        before = calls
        assert_svg(self, wolfe_conditions_svg(search, figure={"width": 840, "height": 620}))
        assert_svg(self, wolfe_conditions_svg(run["history"][0]["line_search"]))
        self.assertEqual(calls, before)

        inconsistent = search.copy()
        inconsistent["acceptance_condition"] = "wolfe"
        with self.assertRaisesRegex(ValueError, "acceptance_condition"):
            wolfe_conditions_svg(inconsistent)
        search["history"] = []
        with self.assertRaisesRegex(ValueError, "retained"):
            wolfe_conditions_svg(search)

    def test_result_dashboard_reports_its_panels_and_missing_values(self) -> None:
        """`point_optimization_results_svg` reports its panels, counts missing values, and rejects invalid names."""
        grid = objective_landscape(PATH[0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, sphere, resolution=6)
        values = grid.values
        values[0, 0] = np.inf
        result = point_optimization_results_svg(
            [0.0, 1.0, 2.0], PATH, [4.5, float("nan"), 0.125], LOWER, UPPER, feasible=[None, True, False],
            landscape={"x": grid.x, "y": grid.y, "objective": values},
            gradient={"origin": PATH[0], "gradient": [3.0, 3.0], "label": "gradient at the start"},
            style={"pairwise_projections": True, "line_type": "semilogy", "contour_levels": 4})
        assert_svg(self, result["figure"])
        self.assertGreaterEqual(result["figure"].skipped, 1)
        kinds = [panel["kind"] for panel in result["panels"]]
        self.assertEqual(kinds[:2], ["design-history", "objective-history"])
        self.assertIn({"kind": "pairwise", "columns": [0, 1]}, result["panels"])
        self.assertIn("contour", kinds)
        with self.assertRaisesRegex(ValueError, "design_variable_names must have one name per design column"):
            point_optimization_results_svg([0.0, 1.0, 2.0], PATH, [3.0, 2.0, 1.0], LOWER, UPPER,
                style={"design_variable_names": []})
        with self.assertRaisesRegex(ValueError, "line_type must be line, stairs, stem"):
            point_optimization_results_svg([0.0, 1.0, 2.0], PATH, [3.0, 2.0, 1.0], LOWER, UPPER,
                style={"line_type": "step"})  # type: ignore[arg-type]

    def test_archive_counts_invalid_rows_and_scalarized_and_summary_views_render(self) -> None:
        """The archive counts invalid rows; the scalarized and summary views produce parsable SVG documents."""
        archive = pareto_archive_svg(PATH, np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0]]), LOWER, UPPER,
            final_population_objectives=np.array([[3.0, 3.0], [np.nan, 1.0]]))
        assert_svg(self, archive)
        self.assertEqual(archive.skipped, 1)
        base = np.array([[4.0, 1.0], [np.inf, 2.0], [1.0, 3.0]])
        assert_svg(self, scalarized_objectives_svg([0.0, 1.0, 2.0], base, [2.5, 2.0, 1.5],
            style={"objective_value_names": None, "scalar_name": "merit"}))
        with self.assertRaisesRegex(ValueError, "objective_value_names must match the objective count"):
            scalarized_objectives_svg([0.0, 1.0, 2.0], base, [2.5, 2.0, 1.5], style={"objective_value_names": []})
        summaries = design_variable_summaries_svg([0.0, 1.0, 2.0], PATH, LOWER, UPPER,
            style={"line_type": "stairs", "maximum_history_ticks": 2})
        self.assertEqual(len(summaries), 2)
        for plot in summaries:
            assert_svg(self, plot)

    def test_progress_views_draw_frames_and_reject_frames_outside_the_record(self) -> None:
        """The five progress views draw frames and reject a frame outside the record."""
        grid = objective_landscape(PATH[0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, sphere, resolution=8)
        contour = grid.background(grid.quantile_levels(4) or [1.0, 2.0])
        self.assertEqual(contour.pair, [0, 1])
        objective = sphere(PATH)
        for frame in [None, 1]:
            assert_svg(self, objective_progress_svg(PATH, [0, 1, 2], objective, LOWER, UPPER, frame=frame,
                contours=[contour], line_type="stem"))
        with self.assertRaises(ValueError):
            objective_progress_svg(PATH, [0, 1, 2], objective, LOWER, UPPER, frame=3)
        steps: list[GradientStep] = [{"iteration": 1, "starting_point": PATH[0], "point": PATH[1], "gradient": [np.nan, 3.0],
            "search_direction": [-1.0, -2.0]}, {"iteration": 2, "starting_point": PATH[1], "point": PATH[2],
            "gradient": [2.0, 1.0], "search_direction": [-1.5, -0.5]}]
        gradient = gradient_progress_svg(PATH[0], steps, LOWER, UPPER, contour=contour, frame=0)
        self.assertEqual(gradient.skipped, 1)
        trials: list[LineSearchTrial] = [{"step_size": 1.0, "objective_value": 2.0, "phase": "backtracking"},
            {"step_size": 0.5, "objective_value": None, "phase": "backtracking"}]
        steps_along = line_search_curve_step_sizes(trials, search_step_size=0.5, discretization=3)
        self.assertEqual(steps_along, [0.0, 0.5, 1.0])
        search = line_search_progress_svg(trials, iteration=1, search_step_size=0.5, design_step_size=0.5,
            converged=True, selected_objective_value=1.0, curve=[3.0, 1.0, 2.0])
        self.assertEqual(search.skipped, 1)
        records: list[ConstraintRecord] = [{"path_row": 0, "violation": 0.5, "feasible": False}, {"path_row": 2, "violation": 0.0, "feasible": True}]
        slice_grid: ConstraintSlice = {"x": grid.x, "y": grid.y, "inequality": [np.add.outer(grid.y, grid.x) - 1.0]}
        assert_svg(self, constraint_progress_svg(PATH, [0, 1, 2], objective, records, LOWER, UPPER,
            tolerance=1e-6, contour=contour, constraints=slice_grid, frame=2))
        population = np.array([[1.0, 1.0], [-1.0, 0.5], [0.5, -1.5]])
        frames: list[PopulationFrame] = [{"iteration": 1, "current": population, "next": population * 0.5}]
        assert_svg(self, population_progress_svg(frames, population, LOWER, UPPER, method="Particle swarm",
            contour=contour))
        self.assertEqual(objective_progress_pairs(3), ([[0, 1], [0, 2], [1, 2]], 3))
        self.assertEqual(objective_progress_pairs(3, panel_budget=2), ([[0, 1]], 3))
        self.assertEqual(population_matrix_pairs(4), [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]])
        self.assertEqual(POPULATION_MATRIX_VARIABLES, 6)
        self.assertEqual(design_limits(-1.0, 1.0, [0.0, 0.5], True), (-1.0, 1.0))
        self.assertEqual(design_limits(-1.0, 1.0, [0.0, 0.5], False), (0.0, 0.5))

    def test_landscape_batches_cap_and_callback_errors(self) -> None:
        """Landscape batches keep the values, the cap rejects a grid before any call, and callback errors propagate."""
        calls: list[int] = []

        def counted(designs: FloatArray) -> FloatArray:
            """Record each batch size and return the test landscape with one unavailable value."""
            calls.append(len(designs))
            values = sphere(designs)
            values[np.all(designs == 2.0, axis=1)] = np.inf
            return values.reshape(-1, 1)

        whole = objective_landscape([0.0, 0.0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, counted, resolution=5)
        batched = objective_landscape([0.0, 0.0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, counted,
            resolution=5, batch_size=7)
        self.assertEqual(calls, [25, 7, 7, 7, 4])
        np.testing.assert_array_equal(whole.values, batched.values)
        self.assertEqual((whole.first, whole.second, whole.values.shape, whole.unavailable_points), (0, 1, (5, 5), 1))
        with self.assertRaisesRegex(ValueError, "more than max_evaluations"):
            objective_landscape([0.0, 0.0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, counted,
                resolution=5, max_evaluations=10)
        self.assertEqual(len(calls), 5)
        failure = KeyError("model rejected the batch")

        def failing(designs: FloatArray) -> FloatArray:
            """Raise one known exception for every batch."""
            raise failure

        with self.assertRaises(KeyError) as caught:
            objective_landscape([0.0, 0.0], 0, 1, (-2.0, 2.0), (-2.0, 2.0), LOWER, UPPER, failing, resolution=3)
        self.assertIs(caught.exception, failure)
        self.assertEqual(check_landscape_budget(2, resolution=3), 18)
        rebuilt = LandscapeGrid(0, 1, whole.x, whole.y, whole.values)
        self.assertEqual(rebuilt.unavailable_points, 1)
        self.assertEqual(rebuilt.contours([1.0, 2.0]).skipped_cells, 1)
        with self.assertRaisesRegex(ValueError, "must not be NaN or negative infinity"):
            LandscapeGrid(0, 1, whole.x, whole.y, np.full((5, 5), -np.inf))

    def test_frame_writers_publish_every_frame_once(self) -> None:
        """`write_frame_sequence` and `write_gif` write every selected frame once."""
        plots = [history_frame(k) for k in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            sequence = write_frame_sequence(folder, "history", plots, selected_frames=[0, 2], slider_label="record")
            self.assertEqual(sequence["frames"], [0, 2])
            self.assertEqual(sequence["initial_position"], 1)
            self.assertEqual(sequence["plotted"], plots[0].plotted + plots[2].plotted)
            self.assertTrue(all(Path(path).is_file() for path in sequence["files"]))
            manifest = json.loads((Path(sequence["folder"]) / "frames.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["slider_label"], "record")
            summary = write_gif(Path(folder) / "history.gif", plots, frames_per_second=4.0, quantization_speed=30)
            self.assertEqual((summary["frame_count"], summary["delay_centiseconds"]), (3, 25))
            self.assertTrue(Path(summary["path"]).read_bytes().startswith(b"GIF8"))
            with self.assertRaisesRegex(ValueError, "selected frame 5 is outside the 3 frames"):
                write_frame_sequence(folder, "history", plots, selected_frames=[5])


def history_frame(frame: int) -> SvgPlot:
    """Return line-search frame `frame` of a fixed three-trial search, one figure of one size."""
    trials: list[LineSearchTrial] = [{"step_size": 1.0, "objective_value": 3.0, "phase": "bracketing"},
        {"step_size": 0.5, "objective_value": 1.5, "phase": "sectioning"},
        {"step_size": 0.25, "objective_value": 2.0, "phase": "sectioning"}]
    return line_search_progress_svg(trials, iteration=1, search_step_size=0.5, design_step_size=0.5,
        converged=True, selected_objective_value=1.5, frame=frame)


if __name__ == "__main__":
    unittest.main()
