"""Check that the population stage views and the Bayesian figures reach the native views."""

import unittest
from xml.etree import ElementTree

import numpy as np

from designoptrs import (
    MAX_STAGE_PAIR_ROWS, SvgPlot, bayesian_frame_svg, bayesian_history_acquisition_points,
    bayesian_history_acquisition_series, bayesian_history_objective_axis_is_logarithmic, bayesian_history_objective_points,
    bayesian_history_segments, bayesian_history_svg, population_stage_data, population_stage_svg,
)
from designoptrs.contracts import (
    BayesianFrame, BayesianHistory, PopulationStageData, PopulationStageHistory, StagePanel,
)

SVG = "{http://www.w3.org/2000/svg}svg"
LOWER = np.array([-2.0, -2.0])
UPPER = np.array([2.0, 2.0])
START = np.array([[1.0, 1.0], [-1.0, 0.5], [0.5, -1.5], [-0.5, -0.5]])


def assert_svg(case: unittest.TestCase, plot: SvgPlot) -> None:
    """Assert that a figure is one parsable SVG document."""
    case.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)


def stage_history(stage: str) -> PopulationStageHistory:
    """Return a one-generation history of four members in two variables for `stage`."""
    moved = START * 0.5
    if stage == "differential_evolution":
        trials = moved.copy()
        trials[3, 1] = np.nan
        record = {"stage": stage, "iteration": 1, "starting_population": START,
            "donor_indices": np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]), "donor_vectors": moved,
            "trial_vectors": trials, "accepted": [True, False, True, False]}
    elif stage == "genetic_algorithm":
        record = {"stage": stage, "iteration": 1, "starting_population": START,
            "parent_indices": [[0, 1], [2, 3]], "offspring": moved, "mutated": moved + 0.1,
            "crossover_is_offspring": [True, True, False, False], "mutation_is_mutated": [True, False, True, False],
            "survivor_is_new": [True, False, False, True]}
    else:
        record = {"stage": stage, "iteration": 1, "starting_population": START, "population": moved,
            "velocities": moved - START, "starting_personal_best_positions": START,
            "starting_global_best_position": None}
    return {"lower": LOWER, "upper": UPPER, "initial_population": START, "records": [record]}  # type: ignore[typeddict-item]


def bayesian_frame(*, initial: bool) -> BayesianFrame:
    """Return a five-point Bayesian frame: the initial frame or an iteration frame with one new design."""
    design = np.linspace(0.0, 1.0, 5)
    return {"title": "Bayesian optimization, iteration 1", "design": design, "mean": design ** 2,
        "standard_deviation": np.full(5, 0.1), "mean_label": "surrogate mean (updated)",
        "objective_curve": {"label": "objective (true)", "points": np.column_stack([design, design ** 2])},
        "earlier_designs": [[0.0, 0.0], [1.0, np.nan]], "earlier_label": "earlier design",
        "new_designs": [] if initial else [[0.5, 0.25]],
        "acquisition": {"name": "expected improvement", "abbreviation": "EI",
            "values": None if initial else [0.0, 0.1, 0.3, 0.1, 0.0],
            "zero_test": {"scale": 1.0, "scale_label": "objective range"}}}


class PopulationStageViewBehavior(unittest.TestCase):
    """Keep the record mappings, the frames, and the geometry of the stage views explicit."""

    def test_stage_views_draw_each_stage_and_return_their_geometry(self) -> None:
        """Protect `population_stage_svg` and `population_stage_data` for the three stages.

        Each stage draws a static view and frame 0. The geometry dictionary has exactly the keys of
        `PopulationStageData` and `StagePanel`, four panels per pair for differential evolution and
        one for particle swarm, and a NaN trial is kept in the layer points and counted as skipped.
        """
        for stage, panels in [("differential_evolution", 4), ("genetic_algorithm", 4), ("particle_swarm", 1)]:
            with self.subTest(stage=stage):
                history = stage_history(stage)
                for frame in [None, 0]:
                    assert_svg(self, population_stage_svg(history, frame=frame, style={"show_grid": False}))
                data = population_stage_data(history, frame=0)
                self.assertEqual(set(data), set(PopulationStageData.__required_keys__))
                self.assertEqual(set(data["panels"][0]), set(StagePanel.__required_keys__))
                self.assertEqual((data["stage"], data["iteration"], data["population_size"]), (stage, 1, 4))
                self.assertEqual(data["pairs"], [[0, 1]])
                self.assertEqual(len(data["panels"]), panels)
        plot = population_stage_svg(stage_history("differential_evolution"), frame=0)
        self.assertGreaterEqual(plot.skipped, 1)
        grid = np.linspace(-2.0, 2.0, 5)
        contour = {"x": grid, "y": grid, "values": np.add.outer(grid ** 2, grid ** 2)}
        assert_svg(self, population_stage_svg(stage_history("particle_swarm"), contour=contour,
            style={"number_of_columns": 1}))
        self.assertEqual(MAX_STAGE_PAIR_ROWS, 3)

    def test_stage_views_reject_invalid_records_before_drawing(self) -> None:
        """Protect the input checks of the stage record mappings.

        An unknown stage, a key of another stage, a mixed history, an empty names sequence, and a
        frame outside the records raise ValueError with the native or binding message.
        """
        history = stage_history("genetic_algorithm")
        record = dict(history["records"][0])
        with self.assertRaisesRegex(ValueError, "stage must be differential_evolution, genetic_algorithm, or particle_swarm"):
            population_stage_svg({**history, "records": [{**record, "stage": "genetic-algorithm"}]})  # type: ignore[typeddict-item]
        with self.assertRaisesRegex(ValueError, "unknown plotting field: velocities"):
            population_stage_svg({**history, "records": [{**record, "velocities": START}]})  # type: ignore[typeddict-item]
        mixed = {**history, "records": [*history["records"], *stage_history("particle_swarm")["records"]]}
        with self.assertRaisesRegex(ValueError, "population stage records must come from one algorithm"):
            population_stage_data(mixed)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "variable_names must contain one name per design variable"):
            population_stage_svg(history, style={"variable_names": []})
        with self.assertRaisesRegex(ValueError, "frame 3 is outside the 1 frames"):
            population_stage_svg(history, frame=3)


class BayesianFigureBehavior(unittest.TestCase):
    """Keep the Bayesian frame and history mappings and the history inspection helpers explicit."""

    def test_bayesian_frames_draw_initial_and_iteration_frames_of_one_size(self) -> None:
        """Protect `bayesian_frame_svg`: None values mark the initial frame and the frames share one size.

        A NaN earlier design is skipped and counted, and a grid that does not increase strictly
        raises the native ValueError.
        """
        initial = bayesian_frame_svg(bayesian_frame(initial=True))
        iteration = bayesian_frame_svg(bayesian_frame(initial=False))
        bare = bayesian_frame_svg(bayesian_frame(initial=False), include_legend=False)
        for plot in [initial, iteration, bare]:
            assert_svg(self, plot)
            self.assertEqual(plot.skipped, 1)
        sizes = [ElementTree.fromstring(plot.svg).attrib["height"] for plot in [initial, iteration]]
        self.assertEqual(sizes[0], sizes[1])
        broken = bayesian_frame(initial=False)
        broken["design"] = np.array([0.0, 0.5, 0.5, 0.75, 1.0])
        with self.assertRaisesRegex(ValueError, "strictly increasing design grid"):
            bayesian_frame_svg(broken)

    def test_bayesian_history_reads_result_records_and_breaks_lines_at_gaps(self) -> None:
        """Protect `bayesian_history_svg` and its four inspection helpers.

        Records may carry other result keys. A missing initial value is NaN, a record without
        scores has a NaN acquisition point, a retention gap breaks the segments, and a wide positive
        history selects the logarithmic axis.
        """
        records = [{"iteration": 1, "objective_value": 10.0, "predicted_improvement": np.array([0.5, 2.0]),
            "point": np.array([0.1])}, {"iteration": 2, "objective_value": 1.0, "predicted_improvement": np.array([])},
            {"iteration": 4, "objective_value": 0.01, "predicted_improvement": np.array([0.25])}]
        history: BayesianHistory = {"initial_objective_value": None, "records": records, "n_iterations": 5}  # type: ignore[typeddict-item]
        assert_svg(self, bayesian_history_svg(history))
        objective = bayesian_history_objective_points(history)
        self.assertEqual(objective.shape, (4, 2))
        self.assertTrue(np.isnan(objective[0, 1]))
        acquisition = bayesian_history_acquisition_points(history)
        np.testing.assert_array_equal(acquisition[[0, 2]], [[1.0, 2.0], [4.0, 0.25]])
        self.assertTrue(np.isnan(acquisition[1, 1]))
        self.assertEqual(bayesian_history_segments(objective), [[1, 2], [3]])
        self.assertTrue(bayesian_history_objective_axis_is_logarithmic(history))
        with self.assertRaisesRegex(ValueError, "missing plotting field: predicted_improvement"):
            bayesian_history_svg({**history, "records": [{"iteration": 1, "objective_value": 1.0}]})  # type: ignore[typeddict-item]

    def test_bayesian_views_name_the_score_kind_of_modeled_feasibility(self) -> None:
        """Protect the key `acquisition_kind` of the acquisition panel and of the history records.

        A frame of kind "feasibility_weighted" labels its score `EI × PF`, and a frame of kind "feasibility" names
        the probability of feasibility; the default frame keeps the plain acquisition label. A history with two
        kinds draws one series per kind, in the kind order of the helper, under the label `search score`.
        An unknown kind raises before drawing.
        Regression: the binding keeps the fixed kind "acquisition", so a feasibility-weighted score is labeled
        as the plain acquisition, or the series helper is missing.
        """
        weighted = bayesian_frame(initial=False)
        weighted["acquisition"]["acquisition_kind"] = "feasibility_weighted"
        weighted_svg = bayesian_frame_svg(weighted).svg
        self.assertIn("EI \u00d7 PF", weighted_svg)
        self.assertIn("probability of feasibility (PF)", weighted_svg)
        feasibility = bayesian_frame(initial=False)
        feasibility["acquisition"]["acquisition_kind"] = "feasibility"
        self.assertIn("no feasible observation yet", bayesian_frame_svg(feasibility).svg)
        plain_svg = bayesian_frame_svg(bayesian_frame(initial=False)).svg
        self.assertNotIn("probability of feasibility", plain_svg)
        records = [{"iteration": 1, "objective_value": 1.0, "predicted_improvement": np.array([0.5]),
            "acquisition_kind": "feasibility"}, {"iteration": 2, "objective_value": 0.5,
            "predicted_improvement": np.array([0.25, 0.75]), "acquisition_kind": "feasibility_weighted"},
            {"iteration": 3, "objective_value": 0.25, "predicted_improvement": np.array([0.125]),
            "acquisition_kind": "feasibility_weighted"}]
        history: BayesianHistory = {"initial_objective_value": 2.0, "records": records, "n_iterations": 3}  # type: ignore[typeddict-item]
        series = bayesian_history_acquisition_series(history)
        self.assertEqual([kind for kind, _ in series], ["feasibility_weighted", "feasibility"])
        np.testing.assert_array_equal(series[0][1], [[2.0, 0.75], [3.0, 0.125]])
        np.testing.assert_array_equal(series[1][1], [[1.0, 0.5]])
        history_svg = bayesian_history_svg(history)
        assert_svg(self, history_svg)
        self.assertIn("search score", history_svg.svg)
        self.assertIn("largest-feasibility-weighted", history_svg.svg)
        self.assertEqual([kind for kind, _ in bayesian_history_acquisition_series({**history, "records": records[:1]})],
                         ["feasibility"])
        with self.assertRaisesRegex(ValueError, "^acquisition_kind must be acquisition, feasibility_weighted, or feasibility$"):
            bayesian_history_svg({**history, "records": [{**records[0], "acquisition_kind": "PF"}]})  # type: ignore[typeddict-item]


if __name__ == "__main__":
    unittest.main()
