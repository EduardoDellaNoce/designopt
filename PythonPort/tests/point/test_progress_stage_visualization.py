"""Tests for the algorithm-stage and Bayesian progress visualizations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.quiver import Quiver

from designopt.point.bayesian import bayesian_optimization
from designopt.point.options import (
    BayesianOptions,
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    ParticleSwarmOptions,
)
from designopt.point.plotting import (
    AnimationController,
    PlotOptions,
    ProgressStyleOptions,
    plot_bayesian,
    plot_bayesian_progress_1d,
    plot_differential_evolution_progress,
    plot_genetic_algorithm_progress,
    plot_particle_swarm_progress,
    plot_population_progress,
)
from designopt.point.population import (
    differential_evolution,
    genetic_algorithm,
    particle_swarm,
)
from designopt.point.problem import OptimizationProblem
from designopt.point.results import DifferentialEvolutionIteration, PopulationOptimizationResult

matplotlib.use("Agg")


def _quadratic_problem(dimension: int) -> OptimizationProblem:
    """Create a deterministic bounded quadratic problem."""

    return OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.5),
        -np.ones(dimension),
        np.ones(dimension),
    )


def _differential_evolution_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Run a short reproducible differential-evolution optimization."""

    return differential_evolution(
        _quadratic_problem(dimension),
        options=DifferentialEvolutionOptions(
            max_iterations=2,
            population_size=6,
            generator=np.random.default_rng(21),
        ),
    )


def _genetic_algorithm_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Run a short reproducible genetic-algorithm optimization."""

    return genetic_algorithm(
        _quadratic_problem(dimension),
        options=GeneticAlgorithmOptions(
            max_iterations=2,
            population_size=6,
            generator=np.random.default_rng(22),
        ),
    )


def _particle_swarm_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Run a short reproducible particle-swarm optimization."""

    return particle_swarm(
        _quadratic_problem(dimension),
        options=ParticleSwarmOptions(
            max_iterations=2,
            population_size=6,
            generator=np.random.default_rng(23),
        ),
    )


def _legend_labels(axis: plt.Axes) -> tuple[str, ...]:
    """Return the legend entry texts of one axis."""

    legend = axis.get_legend()
    assert legend is not None
    return tuple(text.get_text() for text in legend.get_texts())


def _scatters(axis: plt.Axes) -> tuple[PathCollection, ...]:
    """Return every scatter artist of one axis in creation order."""

    return tuple(artist for artist in axis.collections if isinstance(artist, PathCollection))


def _scatter_offsets(axis: plt.Axes) -> tuple[np.ndarray, ...]:
    """Return the offsets of every scatter artist of one axis."""

    return tuple(np.asarray(artist.get_offsets()) for artist in _scatters(axis))


def _face_color(artist: PathCollection) -> np.ndarray:
    """Return the opaque face color of one scatter artist."""

    return np.asarray(artist.get_facecolor())[0, :3]


class DifferentialEvolutionStageTest(unittest.TestCase):
    """Donor, trial, and survivor artists of the differential-evolution stages."""

    def setUp(self) -> None:
        """Close every figure created by a previous test."""

        self.addCleanup(plt.close, "all")

    def test_four_panels_carry_the_stage_artists_and_legends(self) -> None:
        """Each variable pair receives the four differential-evolution panels."""

        plotted = plot_differential_evolution_progress(
            _differential_evolution_result(), show_contour=False
        )
        self.assertNotIsInstance(plotted, AnimationController)
        assert not isinstance(plotted, AnimationController)
        self.assertEqual(len(plotted.axes), 4)
        self.assertEqual(
            tuple(axis.get_title() for axis in plotted.axes),
            (
                "Mutation Selection",
                "Donor Vector Computation",
                "Recombination",
                "Selection",
            ),
        )
        self.assertEqual(_legend_labels(plotted.axes[0]), ("Current Population", "Selected Donors"))
        self.assertEqual(
            _legend_labels(plotted.axes[1]),
            ("Current Population", "Selected Donors", "Donor Vector"),
        )
        self.assertEqual(
            _legend_labels(plotted.axes[2]),
            (
                "Population (Not Included)",
                "Donor (Not Included)",
                "Trial Vector (from Population)",
                "Trial Vector (from Donor)",
            ),
        )
        self.assertEqual(
            _legend_labels(plotted.axes[3]),
            (
                "Population Not Maintained",
                "Donor Not Maintained",
                "Trial (Population) Maintained",
                "Trial (Donor) Maintained",
            ),
        )
        self.assertEqual(len(_scatter_offsets(plotted.axes[0])), 2)
        self.assertEqual(len(_scatter_offsets(plotted.axes[1])), 3)
        self.assertEqual(len(_scatter_offsets(plotted.axes[2])), 4)
        self.assertEqual(len(_scatter_offsets(plotted.axes[3])), 4)
        connectors = [
            artist for artist in plotted.axes[0].collections if isinstance(artist, LineCollection)
        ]
        self.assertEqual(len(connectors), 1)

    def test_stage_artists_show_the_recorded_donor_and_trial_data(self) -> None:
        """Donor vectors and trial-vector splits come from the retained trace."""

        result = _differential_evolution_result()
        plotted = plot_differential_evolution_progress(result, show_contour=False)
        assert not isinstance(plotted, AnimationController)
        record = result.history[-1]
        current = result.history[-2].population
        donors = np.asarray(record.donor_vectors)
        use_donor = np.asarray(record.recombination_mask, dtype=bool)
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[1])[2], donors)
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[2])[0], current[use_donor])
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[2])[1], donors[~use_donor])
        accepted = np.asarray(record.accepted)
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[3])[0], current[accepted])
        segments = plotted.axes[0].collections[0].get_segments()
        self.assertEqual(len(segments), np.asarray(record.donor_indices).shape[0])

    def test_recombination_mask_disambiguates_coincidental_donor_equality(self) -> None:
        """The renderer trusts the recorded mask, not trial/donor equality.

        A donor vector that coincidentally equals the population vector it
        was *not* selected to replace must not be classified as "used".
        """

        result = _differential_evolution_result()
        current = result.history[-2].population
        template = result.history[-1]
        donors = np.asarray(template.donor_vectors, dtype=np.float64).copy()
        trials = np.asarray(template.trial_vectors, dtype=np.float64).copy()
        # Force individual 0's donor to coincidentally equal its population
        # vector, but record that it was *not* selected for recombination.
        donors[0] = current[0]
        trials[0] = current[0]
        recombination_mask = np.asarray(template.recombination_mask, dtype=bool).copy()
        recombination_mask[0] = False
        record = DifferentialEvolutionIteration(
            iteration=template.iteration,
            best_x=template.best_x,
            best_fun=template.best_fun,
            population=template.population,
            population_objectives=template.population_objectives,
            donor_indices=template.donor_indices,
            donor_vectors=donors,
            trial_vectors=trials,
            recombination_mask=recombination_mask,
            accepted=template.accepted,
        )
        history = (*tuple(result.history[:-1]), record)
        rebuilt = replace(result, history=history)
        plotted = plot_differential_evolution_progress(rebuilt, show_contour=False)
        assert not isinstance(plotted, AnimationController)
        # Individual 0's donor is coincidentally equal to the population
        # vector; since it was not selected (mask False), it must appear
        # among the excluded donor markers, not the "trial from donor" ones.
        excluded_donors = _scatter_offsets(plotted.axes[2])[1]
        included_from_donor = _scatter_offsets(plotted.axes[2])[3]
        self.assertTrue(np.any(np.all(np.isclose(excluded_donors, donors[0]), axis=1)))
        if included_from_donor.size:
            self.assertFalse(np.any(np.all(np.isclose(included_from_donor, donors[0]), axis=1)))

    def test_stage_style_options_override_every_stage_marker(self) -> None:
        """Every restored differential-evolution artist has a style hook."""

        plotted = plot_differential_evolution_progress(
            _differential_evolution_result(),
            show_contour=False,
            style_options=ProgressStyleOptions(
                stage_scatter={"alpha": 0.5},
                stage_line={"color": "black"},
                donor_vector={"color": "orange"},
                selected_donor={"color": "brown"},
                trial_vector={"color": "olive"},
                population_not_in_trial={"color": "pink"},
                donor_not_in_trial={"color": "navy"},
                population_not_maintained={"color": "teal"},
                trial_vector_not_maintained={"color": "gold"},
            ),
        )
        assert not isinstance(plotted, AnimationController)
        self.assertAlmostEqual(float(_scatters(plotted.axes[0])[0].get_alpha()), 0.5)
        selection_lines = plotted.axes[0].collections[0]
        assert isinstance(selection_lines, LineCollection)
        np.testing.assert_allclose(selection_lines.get_color()[0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[1])[2]), matplotlib.colors.to_rgb("orange")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[1])[1]), matplotlib.colors.to_rgb("brown")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[2])[0]), matplotlib.colors.to_rgb("pink")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[2])[1]), matplotlib.colors.to_rgb("navy")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[3])[0]), matplotlib.colors.to_rgb("teal")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[3])[1]), matplotlib.colors.to_rgb("gold")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[3])[3]), matplotlib.colors.to_rgb("olive")
        )

    def test_animation_and_multiple_pairs_use_a_row_per_variable_pair(self) -> None:
        """Three variables produce three pair rows of four stage panels."""

        result = _differential_evolution_result(3)
        controller = plot_population_progress(
            result, stage="auto", show_contour=False, animate=True, include_legend=False
        )
        assert isinstance(controller, AnimationController)
        self.assertEqual(controller.frame_count, len(result.history))
        artists = controller.set_frame(0)
        self.assertGreater(len(artists), 0)
        self.assertEqual(len(controller.figure.axes) - (controller.slider is not None), 12)
        self.assertIn("Differential Evolution Iteration 1", controller.figure.get_suptitle())
        controller.figure.canvas.draw()


class GeneticAlgorithmStageTest(unittest.TestCase):
    """Parent, offspring, mutation, and survivor artists of the genetic stages."""

    def setUp(self) -> None:
        """Close every figure created by a previous test."""

        self.addCleanup(plt.close, "all")

    def test_four_panels_carry_the_stage_artists_and_legends(self) -> None:
        """Each variable pair receives the four genetic-algorithm panels."""

        plotted = plot_genetic_algorithm_progress(_genetic_algorithm_result(), show_contour=False)
        assert not isinstance(plotted, AnimationController)
        self.assertEqual(len(plotted.axes), 4)
        self.assertEqual(
            tuple(axis.get_title() for axis in plotted.axes),
            (
                "Selection of Parents",
                "Crossover Step",
                "Mutation Step",
                "Selection of Next Generation",
            ),
        )
        self.assertEqual(
            _legend_labels(plotted.axes[0]), ("Current Population", "Selected Parents")
        )
        self.assertEqual(
            _legend_labels(plotted.axes[1]),
            ("Current Population", "Offspring", "Selected Parents"),
        )
        self.assertEqual(
            _legend_labels(plotted.axes[2]),
            (
                "Population (Not Included)",
                "Population (Included)",
                "Offspring",
                "Mutated",
            ),
        )
        self.assertEqual(
            _legend_labels(plotted.axes[3]),
            (
                "Population Not Maintained",
                "Mutation Not Maintained",
                "Population Maintained",
                "Mutation Maintained",
            ),
        )
        self.assertEqual(len(_scatter_offsets(plotted.axes[2])), 4)
        self.assertEqual(
            len([a for a in plotted.axes[1].collections if isinstance(a, LineCollection)]), 2
        )

    def test_stage_artists_show_the_recorded_offspring_and_survivors(self) -> None:
        """Offspring, mutated, and survivor artists come from the retained trace."""

        result = _genetic_algorithm_result()
        plotted = plot_genetic_algorithm_progress(result, show_contour=False)
        assert not isinstance(plotted, AnimationController)
        record = result.history[-1]
        current = result.history[-2].population
        is_parent = np.zeros(current.shape[0], dtype=bool)
        is_parent[np.unique(np.asarray(record.parent_indices))] = True
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[0])[1], current[is_parent])
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[2])[3], np.asarray(record.mutated))
        use_new = np.asarray(record.survivor_is_new)
        np.testing.assert_allclose(_scatter_offsets(plotted.axes[3])[0], current[use_new])
        np.testing.assert_allclose(
            _scatter_offsets(plotted.axes[3])[3], np.asarray(record.mutated)[use_new]
        )

    def test_stage_style_options_override_every_stage_marker(self) -> None:
        """Every restored genetic-algorithm artist has a style hook."""

        plotted = plot_genetic_algorithm_progress(
            _genetic_algorithm_result(),
            show_contour=False,
            style_options=ProgressStyleOptions(
                selection_parents={"color": "orange"},
                crossover_offspring={"color": "brown"},
                mutation_population_not_contributing={"color": "pink"},
                mutation_population_mutated={"color": "navy"},
                selection_population_not_maintained={"color": "teal"},
                selection_mutated_not_maintained={"color": "gold"},
            ),
        )
        assert not isinstance(plotted, AnimationController)
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[0])[1]), matplotlib.colors.to_rgb("orange")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[1])[1]), matplotlib.colors.to_rgb("brown")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[2])[0]), matplotlib.colors.to_rgb("pink")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[2])[3]), matplotlib.colors.to_rgb("navy")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[3])[0]), matplotlib.colors.to_rgb("teal")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(plotted.axes[3])[1]), matplotlib.colors.to_rgb("gold")
        )


class ParticleSwarmStageTest(unittest.TestCase):
    """Swarm position, best-position, and velocity artists of the swarm stage."""

    def setUp(self) -> None:
        """Close every figure created by a previous test."""

        self.addCleanup(plt.close, "all")

    def test_panel_carries_positions_best_positions_and_velocity_arrows(self) -> None:
        """One panel per pair shows both swarms, both bests, and the velocities."""

        result = _particle_swarm_result()
        plotted = plot_particle_swarm_progress(result, show_contour=False)
        assert not isinstance(plotted, AnimationController)
        self.assertEqual(len(plotted.axes), 1)
        self.assertEqual(
            _legend_labels(plotted.axes[0]),
            (
                "Current Population",
                "Next Population",
                "Individual Best Position",
                "Global Best Position",
                "Velocities",
            ),
        )
        quivers = [artist for artist in plotted.axes[0].collections if isinstance(artist, Quiver)]
        self.assertEqual(len(quivers), 1)
        record = result.history[-1]
        previous = result.history[-2]
        offsets = _scatter_offsets(plotted.axes[0])
        np.testing.assert_allclose(offsets[0], np.asarray(previous.personal_best))
        np.testing.assert_allclose(offsets[1], np.asarray(previous.best_x).reshape(1, -1))
        np.testing.assert_allclose(offsets[2], np.asarray(previous.population))
        np.testing.assert_allclose(offsets[3], np.asarray(record.population))
        np.testing.assert_allclose(
            np.column_stack((quivers[0].U, quivers[0].V)), np.asarray(record.velocities)
        )

    def test_subplot_grid_honors_the_requested_rows_and_columns(self) -> None:
        """``number_of_rows``/``number_of_columns`` control the swarm panel layout."""

        result = _particle_swarm_result(4)
        plotted = plot_particle_swarm_progress(
            result, show_contour=False, number_of_rows=2, number_of_columns=3
        )
        assert not isinstance(plotted, AnimationController)
        requested_grid = plotted.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual((requested_grid.nrows, requested_grid.ncols), (2, 3))
        default_layout = plot_particle_swarm_progress(result, show_contour=False)
        assert not isinstance(default_layout, AnimationController)
        default_grid = default_layout.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual((default_grid.nrows, default_grid.ncols), (2, 3))
        single_row = plot_particle_swarm_progress(result, show_contour=False, number_of_rows=1)
        assert not isinstance(single_row, AnimationController)
        row_grid = single_row.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual((row_grid.nrows, row_grid.ncols), (1, 6))
        with self.assertRaises(ValueError):
            plot_particle_swarm_progress(
                result, show_contour=False, number_of_rows=1, number_of_columns=2
            )
        with self.assertRaises(TypeError):
            plot_particle_swarm_progress(result, show_contour=False, number_of_rows=1.5)

    def test_first_frame_uses_the_initial_swarm_and_style_overrides_apply(self) -> None:
        """Frame zero shows the initial population and the initial optimum."""

        result = _particle_swarm_result()
        controller = plot_particle_swarm_progress(
            result,
            show_contour=False,
            animate=True,
            style_options=ProgressStyleOptions(
                individual_best_position={"color": "orange"},
                global_best_position={"color": "brown"},
                velocities={"color": "red"},
            ),
        )
        assert isinstance(controller, AnimationController)
        controller.set_frame(0)
        axis = controller.figure.axes[0]
        offsets = _scatter_offsets(axis)
        np.testing.assert_allclose(offsets[0], np.asarray(result.initial_population))
        np.testing.assert_allclose(offsets[1], np.asarray(result.initial_x).reshape(1, -1))
        np.testing.assert_allclose(
            _face_color(_scatters(axis)[0]), matplotlib.colors.to_rgb("orange")
        )
        np.testing.assert_allclose(
            _face_color(_scatters(axis)[1]), matplotlib.colors.to_rgb("brown")
        )
        controller.figure.canvas.draw()


class PopulationStageDispatchTest(unittest.TestCase):
    """Stage selection, validation, and the unchanged generic renderer."""

    def setUp(self) -> None:
        """Close every figure created by a previous test."""

        self.addCleanup(plt.close, "all")

    def test_default_stage_keeps_the_generic_current_next_projection(self) -> None:
        """Omitting the stage keeps the two-artist current/next rendering."""

        plotted = plot_population_progress(_genetic_algorithm_result(), show_contour=False)
        assert not isinstance(plotted, AnimationController)
        self.assertEqual(len(plotted.axes), 2)
        self.assertTrue(all(len(axis.collections) == 2 for axis in plotted.axes))

    def test_auto_stage_selects_the_renderer_of_each_recorded_algorithm(self) -> None:
        """``auto`` maps each iteration record type onto its renderer."""

        for result, panels in (
            (_differential_evolution_result(), 4),
            (_genetic_algorithm_result(), 4),
            (_particle_swarm_result(), 1),
        ):
            plotted = plot_population_progress(result, stage="auto", show_contour=False)
            assert not isinstance(plotted, AnimationController)
            self.assertEqual(len(plotted.axes), panels)

    def test_invalid_stage_requests_are_rejected(self) -> None:
        """Unknown stages and mismatched traces raise informative errors."""

        result = _particle_swarm_result()
        with self.assertRaises(ValueError):
            plot_population_progress(result, stage="unknown")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plot_population_progress(result, stage="genetic_algorithm")
        with self.assertRaises(ValueError):
            plot_population_progress(
                _genetic_algorithm_result(), stage="genetic_algorithm", number_of_rows=2
            )

    def test_static_stage_plot_saves_through_plot_options(self) -> None:
        """The stage renderer reuses the shared save and close policy."""

        with TemporaryDirectory() as folder:
            plot_differential_evolution_progress(
                _differential_evolution_result(),
                show_contour=False,
                plot_options=PlotOptions(save_path=folder, close_after_saving=True),
            )
            self.assertEqual(
                [path.name for path in Path(folder).glob("*.png")],
                ["differential_evolution_progress.png"],
            )


class BayesianProgressTest(unittest.TestCase):
    """Per-iteration Bayesian surrogate, acquisition, and sample artists."""

    def setUp(self) -> None:
        """Close every figure created by a previous test."""

        self.addCleanup(plt.close, "all")

    @staticmethod
    def _result() -> object:
        """Run a short reproducible one-dimensional Bayesian optimization."""

        problem = OptimizationProblem.from_bounds(
            lambda points: np.sum((points - 0.25) ** 2, axis=1),
            np.array([[0.0]]),
            np.array([-1.0]),
            np.array([1.0]),
        )
        return bayesian_optimization(
            problem,
            options=BayesianOptions(
                max_iterations=2,
                initial_evaluations=4,
                trial_batch_size=3,
                generator=np.random.default_rng(31),
            ),
        )

    def test_iteration_records_retain_their_refit_surrogates(self) -> None:
        """Every iteration and the initial design keep a usable surrogate."""

        result = self._result()
        self.assertIsNotNone(result.initial_surrogate)
        self.assertTrue(all(item.surrogate is not None for item in result.history))
        grid = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
        self.assertEqual(result.history[0].surrogate.predict(grid).mean.size, 5)

    def test_one_frame_per_iteration_carries_prediction_band_and_acquisition(self) -> None:
        """The initial frame and every iteration frame carry the expected legend entries."""

        result = self._result()
        plots = plot_bayesian_progress_1d(result, number_evaluation_points=64)
        self.assertEqual(len(plots), len(result.history) + 1)
        self.assertEqual(plots[0].axes[0].get_title(), "Initial Data")
        self.assertEqual(
            tuple(text.get_text() for text in plots[0].axes[0].get_legend().get_texts()),
            ("Objective Function", "Model Prediction", "Standard Deviation", "Evaluated Points"),
        )
        for index, plotted in enumerate(plots[1:], start=1):
            axis = plotted.axes[0]
            self.assertEqual(axis.get_title(), f"Iteration {index}")
            self.assertEqual(
                tuple(text.get_text() for text in axis.get_legend().get_texts()),
                (
                    "Objective Function",
                    "Model Prediction",
                    "Standard Deviation",
                    "Previous Points",
                    "Newly Evaluated Points",
                    "Previous Expected Improvement",
                ),
            )
            self.assertEqual(len(axis.lines), 7)
            acquisition = np.asarray(axis.lines[-1].get_ydata())
            self.assertTrue(np.all(acquisition >= -1e-12))

    def test_frames_split_previous_and_newly_evaluated_points(self) -> None:
        """Newly evaluated points of one iteration are drawn separately."""

        result = self._result()
        plots = plot_bayesian_progress_1d(result, number_evaluation_points=32)
        initial_count = result.evaluated_points.shape[0] - sum(
            item.evaluated_points.shape[0] for item in result.history
        )
        self.assertEqual(len(plots[0].axes[0].lines[-1].get_xdata()), initial_count)
        new_points = np.asarray(plots[1].axes[0].lines[5].get_xdata())
        np.testing.assert_allclose(new_points, result.history[0].evaluated_points[:, 0])
        self.assertEqual(
            len(plots[1].axes[0].lines[4].get_xdata()),
            initial_count,
        )

    def test_save_folder_writes_readable_progress_frames_and_closes_owned_figures(self) -> None:
        """Saved frames use the ``InitialData`` and ``Iteration-n`` file names."""

        result = self._result()
        with TemporaryDirectory() as folder:
            plots = plot_bayesian_progress_1d(
                result,
                number_evaluation_points=16,
                save_folder=folder,
                close_figure_after_saving=True,
                save_options={"dpi": 60},
            )
            self.assertEqual(
                sorted(path.name for path in Path(folder).glob("*.png")),
                ["InitialData.png", "Iteration-1.png", "Iteration-2.png"],
            )
            self.assertEqual(len(plots), 3)

    def test_invalid_requests_and_the_snapshot_save_hook(self) -> None:
        """Dimension, grid-size, and save-option validation stay explicit."""

        result = self._result()
        with self.assertRaises(ValueError):
            plot_bayesian_progress_1d(result, number_evaluation_points=1)
        with self.assertRaises(TypeError):
            plot_bayesian_progress_1d(result, save_options=("dpi", 60))  # type: ignore[arg-type]
        multi_dimensional = OptimizationProblem.from_bounds(
            lambda points: np.sum(points**2, axis=1),
            np.array([[0.0, 0.0]]),
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )
        two_dimensional = bayesian_optimization(
            multi_dimensional,
            options=BayesianOptions(
                max_iterations=1,
                initial_evaluations=3,
                trial_batch_size=2,
                generator=np.random.default_rng(32),
            ),
        )
        with self.assertRaises(ValueError):
            plot_bayesian_progress_1d(two_dimensional)
        with TemporaryDirectory() as folder:
            plot_bayesian(result, plot_options=PlotOptions(save_path=folder))
            self.assertEqual(
                [path.name for path in Path(folder).glob("*.png")], ["bayesian_surrogate.png"]
            )


if __name__ == "__main__":
    unittest.main()
