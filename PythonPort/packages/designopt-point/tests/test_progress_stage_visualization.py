"""Check population stage and Bayesian progress figures against recorded evidence.

Literal traces distinguish donors, trials, offspring, survivors, and swarm velocities.
Caller-supplied artist identifiers expose the corresponding public coordinate data.
Bayesian frames separate previous acquisition values from updated prediction curves and newly
evaluated points.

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
from PIL import Image
from point_plot_assertions import assert_xy_data
from point_stage_fixtures import bayesian_stage_result, population_stage_result

from designopt.point.methods.bayesian_optimization import BayesianOptions, bayesian_optimization
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionIteration,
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
from designopt.point.problem import OptimizationProblem
from designopt.point.results import PopulationOptimizationResult


def _quadratic_problem(dimension: int) -> OptimizationProblem:
    """Create a repeatable bounded quadratic problem."""

    return OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.full(dimension, 0.5),
        -np.ones(dimension),
        np.ones(dimension),
    )


def _differential_evolution_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Create a literal differential evolution stage trace."""
    return population_stage_result("differential_evolution", dimension)


def _genetic_algorithm_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Create a literal genetic algorithm stage trace."""
    return population_stage_result("genetic_algorithm", dimension)


def _particle_swarm_result(dimension: int = 2) -> PopulationOptimizationResult:
    """Create a literal particle swarm stage trace."""
    return population_stage_result("particle_swarm", dimension)


def _close_new_figures(original: set[int]) -> None:
    """Close only pyplot figures created by the current test."""

    for number in set(plt.get_fignums()) - original:
        plt.close(number)


def _styles(**overrides: dict[str, object]) -> ProgressStyleOptions:
    """Tag the tested series through caller-controlled Matplotlib style options."""

    names = (
        "current_population",
        "next_population",
        "donor_vector",
        "selected_donor",
        "trial_vector",
        "population_not_in_trial",
        "donor_not_in_trial",
        "population_not_maintained",
        "trial_vector_not_maintained",
        "selection_parents",
        "crossover_offspring",
        "mutation_population_not_contributing",
        "mutation_population_mutated",
        "selection_population_not_maintained",
        "selection_mutated_not_maintained",
        "individual_best_position",
        "global_best_position",
    )
    options = {name: {"gid": name, **overrides.get(name, {})} for name in names}
    options.update({name: value for name, value in overrides.items() if name not in options})
    return ProgressStyleOptions(**options)


def _scatters(axis: plt.Axes) -> tuple[PathCollection, ...]:
    """Return every scatter artist of one axis in creation order."""

    return tuple(artist for artist in axis.collections if isinstance(artist, PathCollection))


def _scatter_by_id(axis: plt.Axes, identifier: str) -> PathCollection:
    """Return the scatter artist for one semantic stage series."""

    return next(artist for artist in _scatters(axis) if artist.get_gid() == identifier)


def _face_color(artist: PathCollection) -> np.ndarray:
    """Return red, green, and blue components from the scatter artist's first face color."""

    return np.asarray(artist.get_facecolor())[0, :3]


class DifferentialEvolutionStageTest(unittest.TestCase):
    """Check donor, trial, and survivor data in differential evolution panels."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.addCleanup(_close_new_figures, set(plt.get_fignums()))

    def test_stage_artists_show_the_recorded_donor_and_trial_data(self) -> None:
        """Donor vectors and trial-vector splits come from the retained trace."""

        result = _differential_evolution_result()
        plotted = plot_differential_evolution_progress(
            result, show_contour=False, style_options=_styles()
        )
        assert not isinstance(plotted, AnimationController)
        record = result.history[-1]
        current = result.history[-2].population
        donors = np.asarray(record.donor_vectors)
        use_donor = np.asarray(record.recombination_mask, dtype=bool)
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[1], "donor_vector").get_offsets(), donors
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[2], "population_not_in_trial").get_offsets(),
            current[use_donor],
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[2], "donor_not_in_trial").get_offsets(),
            donors[~use_donor],
        )
        accepted = np.asarray(record.accepted)
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[3], "population_not_maintained").get_offsets(),
            current[accepted],
        )
        segments = next(
            artist for artist in plotted.axes[0].collections if isinstance(artist, LineCollection)
        ).get_segments()
        self.assertTrue(segments)
        for donor_indices in np.asarray(record.donor_indices):
            selected = current[donor_indices]
            # Changing the first vertex or traversal direction preserves the polygon vertices.
            self.assertTrue(
                any(
                    np.asarray(segment).shape == (len(selected) + 1, 2)
                    and np.allclose(segment[0], segment[-1], atol=1e-12)
                    and all(
                        any(np.allclose(vertex, point, atol=1e-12) for vertex in segment[:-1])
                        for point in selected
                    )
                    for segment in segments
                )
            )

    def test_recombination_mask_disambiguates_coincidental_donor_equality(self) -> None:
        """Use the recorded mask to classify donors even when coordinates coincide.

        A donor that equals a population vector remains unused when its selection mask is false.
        Coordinate equality does not identify a recombination decision.
        """

        result = _differential_evolution_result()
        current = result.history[-2].population
        template = result.history[-1]
        donors = np.asarray(template.donor_vectors, dtype=np.float64).copy()
        trials = np.asarray(template.trial_vectors, dtype=np.float64).copy()
        # Set individual 0's donor equal to its population vector.
        # Keep its recorded recombination decision false.
        donors[0] = current[0]
        trials[0] = current[0]
        recombination_mask = np.asarray(template.recombination_mask, dtype=bool).copy()
        recombination_mask[0] = False
        record = DifferentialEvolutionIteration(
            iteration=template.iteration,
            point=template.point,
            objective_value=template.objective_value,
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
        plotted = plot_differential_evolution_progress(
            rebuilt, show_contour=False, style_options=_styles()
        )
        assert not isinstance(plotted, AnimationController)
        # Individual 0's donor equals its population vector by construction.
        # Its selection mask is False, so the donor is excluded.
        # Draw it among excluded donors. Do not classify it as a donor-derived trial.
        excluded_donors = _scatter_by_id(plotted.axes[2], "donor_not_in_trial").get_offsets()
        included_from_donor = _scatter_by_id(plotted.axes[2], "donor_vector").get_offsets()
        self.assertTrue(np.any(np.all(np.isclose(excluded_donors, donors[0]), axis=1)))
        self.assertFalse(np.any(np.all(np.isclose(included_from_donor, donors[0]), axis=1)))

    def test_stage_style_options_override_every_stage_marker(self) -> None:
        """Caller style options control each differential evolution stage artist."""

        plotted = plot_differential_evolution_progress(
            _differential_evolution_result(),
            show_contour=False,
            style_options=_styles(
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
        self.assertAlmostEqual(
            float(_scatter_by_id(plotted.axes[0], "current_population").get_alpha()), 0.5
        )
        selection_lines = next(
            artist for artist in plotted.axes[0].collections if isinstance(artist, LineCollection)
        )
        np.testing.assert_allclose(selection_lines.get_color()[0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[1], "donor_vector")),
            matplotlib.colors.to_rgb("orange"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[1], "selected_donor")),
            matplotlib.colors.to_rgb("brown"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[2], "population_not_in_trial")),
            matplotlib.colors.to_rgb("pink"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[2], "donor_not_in_trial")),
            matplotlib.colors.to_rgb("navy"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[3], "population_not_maintained")),
            matplotlib.colors.to_rgb("teal"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[3], "trial_vector_not_maintained")),
            matplotlib.colors.to_rgb("gold"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[3], "trial_vector")),
            matplotlib.colors.to_rgb("olive"),
        )

    def test_animation_and_multiple_pairs_use_a_row_per_variable_pair(self) -> None:
        """Three variables produce three pair rows of four stage panels."""

        result = _differential_evolution_result(3)
        controller = plot_population_progress(
            result,
            stage="auto",
            show_contour=False,
            animate=True,
            include_legend=False,
            variable_names=("length", "width", "height"),
            style_options=_styles(),
        )
        assert isinstance(controller, AnimationController)
        self.assertEqual(controller.frame_count, len(result.history))
        artists = controller.set_frame(0)
        self.assertGreater(len(artists), 0)
        self.assertTrue(all(axis.collections for axis in controller.figure.axes if axis.axison))
        self.assertEqual(controller.current_frame, 0)
        names = ("length", "width", "height")
        rows = []
        for first, second in ((0, 1), (0, 2), (1, 2)):
            pair_axes = [
                axis
                for axis in controller.figure.axes
                if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
            ]
            self.assertTrue(pair_axes)
            assert_xy_data(
                pair_axes, "donor_vector", result.history[0].donor_vectors[:, [first, second]]
            )
            positions = [axis.get_subplotspec().rowspan.start for axis in pair_axes]
            self.assertTrue(all(row == positions[0] for row in positions))
            rows.append(positions[0])
        self.assertEqual(len(set(rows)), len(rows))
        controller.figure.canvas.draw()


class GeneticAlgorithmStageTest(unittest.TestCase):
    """Check parent, offspring, mutation, and survivor data in genetic algorithm panels."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.addCleanup(_close_new_figures, set(plt.get_fignums()))

    def test_stage_artists_show_the_recorded_offspring_and_survivors(self) -> None:
        """Offspring, mutated, and survivor artists come from the retained trace."""

        result = _genetic_algorithm_result()
        plotted = plot_genetic_algorithm_progress(
            result, show_contour=False, style_options=_styles()
        )
        assert not isinstance(plotted, AnimationController)
        record = result.history[-1]
        current = result.history[-2].population
        is_parent = np.zeros(current.shape[0], dtype=bool)
        is_parent[np.unique(np.asarray(record.parent_indices))] = True
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[0], "selection_parents").get_offsets(),
            current[is_parent],
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[2], "mutation_population_mutated").get_offsets(),
            np.asarray(record.mutated),
        )
        use_new = np.asarray(record.survivor_is_new)
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[3], "selection_population_not_maintained").get_offsets(),
            current[use_new],
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[3], "mutation_population_mutated").get_offsets(),
            np.asarray(record.mutated)[use_new],
        )

    def test_stage_style_options_override_every_stage_marker(self) -> None:
        """Caller style options control each genetic algorithm stage artist."""

        plotted = plot_genetic_algorithm_progress(
            _genetic_algorithm_result(),
            show_contour=False,
            style_options=_styles(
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
            _face_color(_scatter_by_id(plotted.axes[0], "selection_parents")),
            matplotlib.colors.to_rgb("orange"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[1], "crossover_offspring")),
            matplotlib.colors.to_rgb("brown"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[2], "mutation_population_not_contributing")),
            matplotlib.colors.to_rgb("pink"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[2], "mutation_population_mutated")),
            matplotlib.colors.to_rgb("navy"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[3], "selection_population_not_maintained")),
            matplotlib.colors.to_rgb("teal"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(plotted.axes[3], "selection_mutated_not_maintained")),
            matplotlib.colors.to_rgb("gold"),
        )


class ParticleSwarmStageTest(unittest.TestCase):
    """Check recorded swarm positions, best positions, and velocity vectors."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.addCleanup(_close_new_figures, set(plt.get_fignums()))

    def test_panel_carries_positions_best_positions_and_velocity_arrows(self) -> None:
        """One panel per pair shows both swarms, both bests, and the velocities."""

        result = _particle_swarm_result()
        plotted = plot_particle_swarm_progress(result, show_contour=False, style_options=_styles())
        assert not isinstance(plotted, AnimationController)
        quivers = [artist for artist in plotted.axes[0].collections if isinstance(artist, Quiver)]
        self.assertTrue(quivers)
        record = result.history[-1]
        previous = result.history[-2]
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[0], "individual_best_position").get_offsets(),
            np.asarray(previous.personal_best),
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[0], "global_best_position").get_offsets(),
            np.asarray(previous.point).reshape(1, -1),
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[0], "current_population").get_offsets(),
            np.asarray(previous.population),
        )
        np.testing.assert_allclose(
            _scatter_by_id(plotted.axes[0], "next_population").get_offsets(),
            np.asarray(record.population),
        )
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
        default_layout = plot_particle_swarm_progress(
            result, show_contour=False, style_options=_styles()
        )
        assert not isinstance(default_layout, AnimationController)
        default_grid = default_layout.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual((default_grid.nrows, default_grid.ncols), (2, 3))
        single_row = plot_particle_swarm_progress(result, show_contour=False, number_of_rows=1)
        assert not isinstance(single_row, AnimationController)
        row_grid = single_row.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual((row_grid.nrows, row_grid.ncols), (1, 6))
        with self.assertRaisesRegex(ValueError, "subplot grid"):
            plot_particle_swarm_progress(
                result, show_contour=False, number_of_rows=1, number_of_columns=2
            )
        with self.assertRaisesRegex(TypeError, "number_of_rows"):
            plot_particle_swarm_progress(result, show_contour=False, number_of_rows=1.5)

    def test_first_frame_uses_the_initial_swarm_and_style_overrides_apply(self) -> None:
        """Frame zero shows the initial population and the initial optimum."""

        result = _particle_swarm_result()
        controller = plot_particle_swarm_progress(
            result,
            show_contour=False,
            animate=True,
            style_options=_styles(
                individual_best_position={"color": "orange"},
                global_best_position={"color": "brown"},
                velocities={"color": "red"},
            ),
        )
        assert isinstance(controller, AnimationController)
        controller.set_frame(0)
        axis = controller.figure.axes[0]
        np.testing.assert_allclose(
            _scatter_by_id(axis, "individual_best_position").get_offsets(),
            np.asarray(result.initial_population),
        )
        np.testing.assert_allclose(
            _scatter_by_id(axis, "global_best_position").get_offsets(),
            np.asarray(result.initial_point).reshape(1, -1),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(axis, "individual_best_position")),
            matplotlib.colors.to_rgb("orange"),
        )
        np.testing.assert_allclose(
            _face_color(_scatter_by_id(axis, "global_best_position")),
            matplotlib.colors.to_rgb("brown"),
        )
        controller.figure.canvas.draw()


class PopulationStageDispatchTest(unittest.TestCase):
    """Check stage selection, trace validation, and generic population projections."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.addCleanup(_close_new_figures, set(plt.get_fignums()))

    def test_default_stage_keeps_the_generic_current_next_projection(self) -> None:
        """Generic progress displays the previous and next populations."""

        result = _genetic_algorithm_result()
        plotted = plot_population_progress(result, show_contour=False, style_options=_styles())
        assert not isinstance(plotted, AnimationController)
        for identifier, expected in (
            ("current_population", result.history[-2].population),
            ("next_population", result.history[-1].population),
        ):
            artists = [
                artist
                for axis in plotted.axes
                for artist in _scatters(axis)
                if artist.get_gid() == identifier
            ]
            assert artists
            for coordinates in (expected, expected[:, ::-1]):
                assert any(
                    artist.get_offsets().shape == coordinates.shape
                    and np.allclose(artist.get_offsets(), coordinates, atol=1e-12)
                    for artist in artists
                )

    def test_auto_stage_selects_the_renderer_of_each_recorded_algorithm(self) -> None:
        """Automatic stages display the algorithm's recorded proposal data."""

        for result, identifier, attribute in (
            (_differential_evolution_result(), "donor_vector", "donor_vectors"),
            (_genetic_algorithm_result(), "crossover_offspring", "offspring"),
            (_particle_swarm_result(), "next_population", "population"),
        ):
            plotted = plot_population_progress(
                result, stage="auto", show_contour=False, style_options=_styles()
            )
            assert not isinstance(plotted, AnimationController)
            expected = np.asarray(getattr(result.history[-1], attribute))
            artists = [
                artist
                for axis in plotted.axes
                for artist in _scatters(axis)
                if artist.get_gid() == identifier
            ]
            assert artists
            assert any(
                artist.get_offsets().shape == expected.shape
                and np.allclose(artist.get_offsets(), expected, atol=1e-12)
                for artist in artists
            )

    def test_invalid_stage_requests_are_rejected(self) -> None:
        """Unknown stages and mismatched traces raise informative errors."""

        result = _particle_swarm_result()
        with self.assertRaisesRegex(ValueError, "stage"):
            plot_population_progress(result, stage="unknown")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "population iteration trace"):
            plot_population_progress(result, stage="genetic_algorithm")
        with self.assertRaisesRegex(ValueError, "number_of_rows"):
            plot_population_progress(
                _genetic_algorithm_result(), stage="genetic_algorithm", number_of_rows=2
            )

    def test_static_stage_plot_saves_through_plot_options(self) -> None:
        """The stage drawing routine reuses the shared save and close policy."""

        with TemporaryDirectory() as folder:
            plotted = plot_differential_evolution_progress(
                _differential_evolution_result(),
                show_contour=False,
                plot_options=PlotOptions(save_path=folder, close_after_saving=True),
            )
            self.assertEqual(
                [path.name for path in Path(folder).glob("*.png")],
                ["differential_evolution_progress.png"],
            )
            self.assertFalse(plt.fignum_exists(plotted.figure.number))
            with Image.open(Path(folder, "differential_evolution_progress.png")) as image:
                image.load()
                self.assertGreater(image.width, 1)
                self.assertGreater(image.height, 1)


class BayesianProgressTest(unittest.TestCase):
    """Check saved prediction models, acquisition scales, and sample chronology."""

    def setUp(self) -> None:
        """Register cleanup for new test figures. Preserve existing figures."""

        self.addCleanup(_close_new_figures, set(plt.get_fignums()))

    @staticmethod
    def _solver_result() -> object:
        """Run the selected solver-to-drawing routine integration test case."""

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

    @staticmethod
    def _result() -> object:
        """Create the literal Bayesian trace for drawing routine-only tests."""
        return bayesian_stage_result()

    def test_iteration_records_retain_their_refit_surrogates(self) -> None:
        """Every iteration and the initial design keep a usable surrogate."""

        result = self._solver_result()
        self.assertIsNotNone(result.initial_surrogate)
        self.assertTrue(all(item.surrogate is not None for item in result.history))
        grid = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
        self.assertEqual(result.history[0].surrogate.predict(grid).mean.size, 5)
        initial_count = len(result.evaluated_points) - sum(
            len(item.evaluated_points) for item in result.history
        )
        cumulative = initial_count
        for record in result.history:
            cumulative += len(record.evaluated_points)
            surrogate = record.surrogate
            np.testing.assert_allclose(
                surrogate.training_points, result.evaluated_points[:cumulative]
            )
            np.testing.assert_allclose(
                surrogate.training_values, result.evaluated_objectives[:cumulative]
            )
            predicted = surrogate.predict(record.evaluated_points).mean
            np.testing.assert_allclose(predicted, record.evaluated_objectives, atol=1e-5, rtol=1e-5)

    def test_acquisition_uses_an_independent_nonnegative_scale(self) -> None:
        """Every iteration displays acquisition separately from objective values.

        Expected improvement has its own units and scale, so it uses a separate y-axis.
        """
        result = self._result()
        plots = plot_bayesian_progress_1d(result, number_evaluation_points=64)
        self.assertEqual(len(plots), len(result.history) + 1)
        for plotted in plots[1:]:
            objective_axis, acquisition_axis = plotted.axes[0], plotted.axes[-1]
            self.assertFalse(
                objective_axis.get_shared_y_axes().joined(objective_axis, acquisition_axis)
            )
            self.assertTrue(acquisition_axis.lines)
            for line in acquisition_axis.lines:
                acquisition = np.asarray(line.get_ydata())
                self.assertTrue(np.all(acquisition >= -1e-12))

    def test_frames_split_previous_and_newly_evaluated_points(self) -> None:
        """Newly evaluated points of one iteration are drawn separately."""

        result = self._result()
        plots = plot_bayesian_progress_1d(result, number_evaluation_points=32)
        initial_count = result.evaluated_points.shape[0] - sum(
            item.evaluated_points.shape[0] for item in result.history
        )
        for plot, expected_points, expected_values in (
            (
                plots[0],
                result.evaluated_points[:initial_count],
                result.evaluated_objectives[:initial_count],
            ),
            (plots[1], result.history[0].evaluated_points, result.history[0].evaluated_objectives),
            (
                plots[1],
                result.evaluated_points[:initial_count],
                result.evaluated_objectives[:initial_count],
            ),
        ):
            assert any(
                np.asarray(line.get_xdata()).shape == expected_points[:, 0].shape
                and np.allclose(line.get_xdata(), expected_points[:, 0], atol=1e-12)
                and np.allclose(
                    line.get_ydata(), np.asarray(expected_values).reshape(-1), atol=1e-12
                )
                for line in plot.axes[0].lines
            )

    def test_save_folder_writes_readable_progress_frames_and_closes_owned_figures(self) -> None:
        """Saved progress frames decode as images. Requested cleanup closes their figures."""

        result = self._result()
        with TemporaryDirectory() as folder:
            plots = plot_bayesian_progress_1d(
                result,
                number_evaluation_points=16,
                save_folder=folder,
                close_figure_after_saving=True,
                save_options={"dpi": 60},
            )
            images = tuple(Path(folder).glob("*.png"))
            self.assertTrue(images)
            self.assertTrue(plots)
            for plotted in plots:
                self.assertFalse(plt.fignum_exists(plotted.figure.number))
            for filename in images:
                with Image.open(filename) as image:
                    image.load()
                    self.assertGreater(image.width, 1)
                    self.assertGreater(image.height, 1)
                    self.assertGreater(np.ptp(np.asarray(image)), 0)

    def test_invalid_requests_and_the_snapshot_save_hook(self) -> None:
        """Dimension, grid-size, and save-option validation stay explicit."""

        result = self._result()
        with self.assertRaisesRegex(ValueError, "number_evaluation_points"):
            plot_bayesian_progress_1d(result, number_evaluation_points=1)
        with self.assertRaisesRegex(TypeError, "save_options"):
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
        with self.assertRaisesRegex(ValueError, "one design variable"):
            plot_bayesian_progress_1d(two_dimensional)
        with TemporaryDirectory() as folder:
            plot_bayesian(result, plot_options=PlotOptions(save_path=folder))
            images = tuple(Path(folder).glob("*.png"))
            self.assertTrue(images)
            for filename in images:
                with Image.open(filename) as image:
                    image.load()
                    self.assertGreater(np.ptp(np.asarray(image)), 0)


if __name__ == "__main__":
    unittest.main()
