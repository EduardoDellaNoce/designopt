"""Test active-learning selection, training, and retained evaluation results.

Controlled regression models, classifiers, samplers, and mappings expose selected designs and
callback options.
Check limit and exploration routes, model updates, work counts, and retained histories.

unittest.TestCase groups tests with optional setUp preparation and tearDown cleanup
before and after each test.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.contour import QuadContourSet
from numpy.typing import NDArray

from designopt.core import MappingResult
from designopt.core.geometry import Box
from designopt.surrogate import (
    ActiveLearningSnapshotPolicy,
    BayesianUncertaintyOptions,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    ClassificationPrediction,
    ExplorationCandidateStrategy,
    SnapshotMode,
    SvmActiveLearningOptions,
    find_uncertainty_score,
    plot_top_down_iteration_progress,
    sample_exploration_line_search,
    sample_exploration_optimal_acquisition,
    sample_exploration_random,
    sample_limit_line_search,
    sample_limit_optimal_acquisition,
    sample_limit_random,
    train_bayesian_uncertainty,
    train_svm_active,
    train_top_down,
    train_top_down_mapping,
)
from designopt.surrogate.models import Prediction

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]


@dataclass(slots=True)
class StubSurrogate:
    """Retain training rows and return controlled multi-output predictions.

    Fit and update retain observations without learning a new prediction function.
    This isolates workflow updates from model-fitting accuracy.
    Default predictions repeat the first coordinate across outputs.
    """

    mean_function: Callable[[FloatArray, int], FloatArray] | None = None
    deviation_function: Callable[[FloatArray, int], FloatArray] | None = None
    design_samples: FloatArray | None = None
    measures: FloatArray | None = None

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> StubSurrogate:
        self.design_samples = np.asarray(design_samples, dtype=float).copy()
        values = np.asarray(measures, dtype=float)
        self.measures = values[:, None].copy() if values.ndim == 1 else values.copy()
        return self

    def update(self, design_samples: FloatArray, measures: FloatArray) -> StubSurrogate:
        assert self.design_samples is not None and self.measures is not None
        return StubSurrogate(self.mean_function, self.deviation_function).fit(
            np.vstack((self.design_samples, design_samples)),
            np.vstack((self.measures, measures)),
        )

    def predict(self, design_samples: FloatArray) -> Prediction:
        samples = np.asarray(design_samples, dtype=float)
        assert self.measures is not None
        columns = self.measures.shape[1]
        if self.mean_function is None:
            mean = np.tile(samples[:, :1], (1, columns))
        else:
            mean = np.asarray(self.mean_function(samples, columns), dtype=float)
        if self.deviation_function is None:
            deviation = np.ones_like(mean)
        else:
            deviation = np.asarray(self.deviation_function(samples, columns), dtype=float)
        return Prediction(mean, deviation)


@dataclass(slots=True)
class StubClassifier:
    """Classifier whose decision boundary is at x=0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        distance = np.asarray(designs, dtype=float)[:, 0] - 0.5
        return ClassificationPrediction(distance >= 0, distance)


class RecordingMapping:
    """Return deterministic (reproducible for the same inputs) measures and retain each evaluation
    batch.
    """

    def __init__(self, *, two_performance_outputs: bool = False) -> None:
        self.two_performance_outputs = two_performance_outputs
        self.calls: list[FloatArray] = []

    def response(self, designs: FloatArray) -> MappingResult:
        samples = np.asarray(designs, dtype=float)
        self.calls.append(samples.copy())
        performance = (
            np.column_stack((samples[:, 0], 1.0 - samples[:, 0]))
            if self.two_performance_outputs
            else samples[:, :1]
        )
        return MappingResult(
            performance,
            1.0 - samples[:, :1],
            {"designs": samples.tolist()},
        )


class ActiveLearningWorkflowBehaviorTests(unittest.TestCase):
    """Test active-learning workflow behavior through public Python interfaces."""

    def setUp(self) -> None:
        """Create the common one-dimensional domain and fitted model.

        unittest calls setUp before each test to prepare controlled inputs and record
        resources for later cleanup.
        """

        self.original_figures = set(plt.get_fignums())
        self.box = Box(np.array([0.0]), np.array([1.0]))
        self.model = StubSurrogate().fit(
            np.array([[0.0], [0.5], [1.0]]),
            np.array([[0.0], [0.5], [1.0]]),
        )

    def tearDown(self) -> None:
        """Close figures created by progress-plot tests.

        unittest calls tearDown after each test to clean up resources, including after
        test failures.
        """

        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_random_limit_and_exploration_routes_cover_regions_and_options(self) -> None:
        """Random routes honor counts and vector limits for both outside regions.

        The coordinate model makes each response equal to its design coordinate.
        Inclusive limit boundaries and strict outside regions give analytic selections.
        """

        candidates = np.array([[0.1], [0.25], [0.5], [0.75], [0.9]])

        def sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
        ) -> FloatArray:
            del box, rng
            self.assertEqual(count, 5)
            return candidates.copy()

        limit = sample_limit_random(
            self.model,
            self.box,
            0,
            np.array([0.25, -10.0]),
            np.array([0.75, 10.0]),
            {"NumberOfCandidates": 5},
            sampling_function=sampler,
            region_growth_rate=1.0,
            rng=np.random.default_rng(4),
        )
        self.assertLess(float(np.min(np.abs(limit - np.array([0.25, 0.75])))), 1e-12)
        above = sample_exploration_random(
            self.model,
            self.box,
            0,
            None,
            0.75,
            {"number_of_candidates": 5},
            sampling_function=sampler,
            region_growth_rate=1.0,
        )
        self.assertAlmostEqual(float(above[0, 0]), 0.9, delta=1e-12)
        below = sample_exploration_random(
            self.model,
            self.box,
            0,
            0.25,
            None,
            5,
            sampling_function=sampler,
            region_growth_rate=1.0,
        )
        self.assertAlmostEqual(float(below[0, 0]), 0.1, delta=1e-12)
        with self.assertRaisesRegex(ValueError, "minimum_tolerance"):
            sample_limit_random(
                self.model,
                self.box,
                0,
                0.25,
                0.75,
                5,
                minimum_tolerance_cutoff=0.1,
                maximum_tolerance_cutoff=0.01,
            )

    def test_random_exploration_selects_the_farthest_eligible_candidate(self) -> None:
        """Exploration ranks eligible candidates by their nearest-observation distance.

        Maximin selects the largest such distance.
        The distances for 0.25 and 0.4 are 0.25 and 0.1, respectively.
        Both candidates lie inside the requested response interval.
        """

        candidates = np.array([[0.25], [0.4]])
        selected = sample_exploration_random(
            self.model,
            self.box,
            0,
            0.2,
            0.45,
            2,
            sampling_function=lambda box, count, rng: candidates.copy(),
            region_growth_rate=1.0,
        )
        np.testing.assert_allclose(selected, [[0.25]], rtol=1e-12, atol=1e-12)

    def test_random_routes_retain_the_candidate_closest_to_unreached_limits(self) -> None:
        """Random routes retain a useful proposal when no regional candidate exists.

        Responses 0.4 and 0.95 lie outside the requested interval [0.6, 0.8].
        Their nearest-boundary distances are 0.2 and 0.15, respectively.
        Neither meets the limit route's default maximum cutoff of 0.1.
        Both routes therefore retain 0.95 as the closest predicted-region candidate.
        This fallback does not guarantee region membership.
        """

        candidates = np.array([[0.4], [0.95]])
        for function in (sample_limit_random, sample_exploration_random):
            with self.subTest(function=function.__name__):
                selected = function(
                    self.model,
                    self.box,
                    0,
                    0.6,
                    0.8,
                    2,
                    sampling_function=lambda box, count, rng: candidates.copy(),
                    region_growth_rate=1.0,
                )
                np.testing.assert_allclose(selected, [[0.95]], rtol=1e-12, atol=1e-12)

    def test_point_model_exploration_selects_analytic_maximin_design_from_large_pools(self) -> None:
        """Point-model exploration selects the analytic maximum nearest-observation distance.

        All retained observations lie at the origin in a unit box.
        Candidate distance therefore equals its first coordinate and reaches one at [1, 0].
        These output checks establish numerical selection, not an allocation bound.
        """

        class PointSurrogate(StubSurrogate):
            def predict(self, design_samples: FloatArray) -> Prediction:
                prediction = super().predict(design_samples)
                return Prediction(prediction.mean, None)

        candidate_count = 1_100
        training_count = 1_200
        candidates = np.column_stack(
            (np.linspace(0.0, 1.0, candidate_count), np.zeros(candidate_count))
        )
        training = np.zeros((training_count, 2))
        model = PointSurrogate().fit(training, training[:, :1])
        design_space = Box(np.zeros(2), np.ones(2))
        strategy = ExplorationCandidateStrategy(
            sampler=lambda box, count, rng: candidates.copy(),
            number_candidates=candidate_count,
        )
        request = CandidateRequest(
            model,
            design_space,
            np.array([-np.inf]),
            np.array([np.inf]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
        )

        selection = strategy(request)

        np.testing.assert_allclose(selection.designs, [[1.0, 0.0]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(selection.acquisition, [1.0])

    def test_random_sampling_with_private_generators_is_reproducible(self) -> None:
        """Explicit generators reproduce samples for both accepted option forms."""

        first = sample_exploration_random(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            20,
            region_growth_rate=1.0,
            rng=np.random.default_rng(41),
        )
        second = sample_exploration_random(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            {"NumberOfCandidates": 20},
            region_growth_rate=1.0,
            rng=np.random.default_rng(41),
        )
        limit_first = sample_limit_random(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            20,
            region_growth_rate=1.0,
            rng=np.random.default_rng(42),
        )
        limit_second = sample_limit_random(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            20,
            region_growth_rate=1.0,
            rng=np.random.default_rng(42),
        )
        np.testing.assert_allclose(first, second, atol=1e-12)
        np.testing.assert_allclose(limit_first, limit_second, atol=1e-12)

    def test_narrowed_domain_samplers_preserve_historical_observations(self) -> None:
        """All random and ray routes bound new proposals from exterior historical seeds.

        The limit request selects the exterior lower observation. Exploration selects
        the exterior upper observation. Projected bounds and starts permit bounded work
        while the original observations retain their coordinate and response meaning.
        """
        model = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
        box = Box([0.25], [0.75])
        random_options = {"rng": np.random.default_rng(41)}
        line_options = {
            "initial_point_selector": lambda available, count, rng: np.zeros(count, dtype=int),
            "direction_sampling_function": lambda count, dimension, rng: np.ones(
                (count, dimension)
            ),
            "max_line_search_iterations": 15,
            "rng": np.random.default_rng(42),
        }
        limit_random = sample_limit_random(model, box, 0, -np.inf, 0.5, 2, **random_options)
        explore_random = sample_exploration_random(model, box, 0, None, 0.5, 2, **random_options)
        limit_line = sample_limit_line_search(model, box, 0, -np.inf, 0.5, 2, **line_options)
        explore_line = sample_exploration_line_search(model, box, 0, None, 0.5, 2, **line_options)
        proposals = np.vstack((limit_random, explore_random, limit_line, explore_line))
        self.assertTrue(np.all(box.classify(proposals)[0]))
        self.assertTrue(np.all(np.vstack((limit_random, limit_line)) <= 0.5))
        self.assertTrue(np.all(np.vstack((explore_random, explore_line)) > 0.5))
        np.testing.assert_allclose(limit_line, [[0.5]], atol=1e-4)
        np.testing.assert_allclose(model.design_samples, [[0.0], [1.0]], atol=1e-12)
        np.testing.assert_allclose(model.measures, [[0.0], [1.0]], atol=1e-12)

    def test_line_search_routes_find_boundaries_and_all_exploration_regions(self) -> None:
        """Line routes expose selection, direction, norm, iteration, and random number generator
        (RNG) options.
        """

        def selector(
            available: int,
            count: int,
            rng: np.random.Generator,
        ) -> NDArray[np.int64]:
            del available, rng
            return np.zeros(count, dtype=np.int64)

        def direction(
            count: int,
            dimension: int,
            rng: np.random.Generator,
        ) -> FloatArray:
            del rng
            return np.ones((count, dimension))

        boundary = sample_limit_line_search(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            {"NumberOfCandidates": 1},
            initial_point_selector=selector,
            direction_sampling_function=direction,
            max_line_search_iterations=15,
            rng=np.random.default_rng(7),
        )
        self.assertLess(float(np.min(np.abs(boundary - np.array([0.25, 0.75])))), 1e-3)
        for lower, upper, relation in (
            (0.25, 0.75, lambda value: 0.25 <= value <= 0.75),
            (None, 0.75, lambda value: value > 0.75),
            (0.25, None, lambda value: value < 0.25),
        ):
            first = sample_exploration_line_search(
                self.model,
                self.box,
                0,
                lower,
                upper,
                1,
                initial_point_selector=selector,
                direction_sampling_function=direction,
                max_line_search_iterations=15,
                rng=np.random.default_rng(13),
            )
            second = sample_exploration_line_search(
                self.model,
                self.box,
                0,
                lower,
                upper,
                {"NumberOfCandidates": 1},
                initial_point_selector=selector,
                direction_sampling_function=direction,
                max_line_search_iterations=15,
                rng=np.random.default_rng(13),
            )
            np.testing.assert_allclose(first, second, atol=1e-12)
            self.assertTrue(relation(float(first[0, 0])))

    def test_optimal_routes_forward_callbacks_and_filter_exploration_region(self) -> None:
        """Optimal routes prefer regional candidates and retain a fallback when none qualify.

        Acquisition is a score used to choose the next expensive evaluation.
        If any candidate meets the predicted region, exclude violating candidates.
        If all candidates violate it, retain the bounded candidate with the largest acquisition.
        Predicted-region membership is a preference, not a guaranteed result.
        """

        starts = np.array([[0.2], [0.8]])

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del box, rng
            self.assertEqual(count, 2)
            return starts.copy()

        def acquisition(
            prediction: Prediction,
            lower: FloatArray,
            upper: FloatArray,
            factor: float,
        ) -> FloatArray:
            self.assertAlmostEqual(factor, 3.0, delta=1e-12)
            np.testing.assert_allclose(lower, [0.0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(upper, [1.0], rtol=1e-12, atol=1e-12)
            return prediction.mean[:, 0]

        def optimizer(
            objective: Callable[[FloatArray], FloatArray],
            box: Box,
            start: FloatArray,
            constraint: Callable[[FloatArray], FloatArray] | None,
            rng: np.random.Generator,
        ) -> tuple[FloatArray, float]:
            del box, rng
            if constraint is None:
                return start.copy(), -float(objective(start[None, :])[0])
            return start.copy(), -float(start[0])

        selected = sample_limit_optimal_acquisition(
            self.model,
            self.box,
            0,
            0.0,
            1.0,
            {"ExplorationFactor": 3.0},
            sampling_function=sampler,
            batch_trial_size=2,
            acquisition_function=acquisition,
            optimizer=optimizer,
        )
        np.testing.assert_allclose(selected, [[0.8]], rtol=1e-12, atol=1e-12)

        exploration_starts = np.array([[0.5], [0.9]])
        explored = sample_exploration_optimal_acquisition(
            self.model,
            self.box,
            0,
            0.4,
            0.6,
            sampling_function=lambda box, count, rng: exploration_starts.copy(),
            batch_trial_size=2,
            acquisition_function=lambda prediction, lower, upper, factor: prediction.mean[:, 0],
            optimizer=optimizer,
        )
        np.testing.assert_allclose(explored, [[0.5]], rtol=1e-12, atol=1e-12)

        # Both starts violate [0.4, 0.6]; the best bounded candidate remains useful.
        all_infeasible = sample_exploration_optimal_acquisition(
            self.model,
            self.box,
            0,
            0.4,
            0.6,
            sampling_function=lambda box, count, rng: np.array([[0.8], [0.9]]),
            batch_trial_size=2,
            acquisition_function=lambda prediction, lower, upper, factor: prediction.mean[:, 0],
            optimizer=optimizer,
        )
        np.testing.assert_allclose(all_infeasible, [[0.9]], rtol=1e-12, atol=1e-12)

    def test_sampling_routes_reject_invalid_counts_parameters_and_training(self) -> None:
        """Portable validation covers malformed acquisitions, counts, limits, and models."""

        for value in (0, -1, 1.5, np.inf, np.nan, {"NumberOfCandidates": "three"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sample_exploration_line_search(
                    self.model,
                    self.box,
                    0,
                    0.25,
                    0.75,
                    value,
                )
        for function in (
            sample_exploration_random,
            sample_exploration_line_search,
        ):
            with (
                self.subTest(function=function.__name__),
                self.assertRaisesRegex(ValueError, "NumberOfCandidates"),
            ):
                function(self.model, self.box, 0, 0.0, 1.0, {"WrongField": 1})
        with self.assertRaisesRegex(ValueError, "ExplorationFactor"):
            sample_limit_optimal_acquisition(
                self.model,
                self.box,
                0,
                0.0,
                1.0,
                {"WrongField": 1},
            )
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            sample_limit_random(self.model, self.box, 0, 2.0, 1.0, 1)
        empty_model = StubSurrogate()
        with self.assertRaisesRegex(ValueError, "fitted training data"):
            sample_limit_random(empty_model, self.box, 0, 0.0, 1.0, 1)

    def test_bayesian_uncertainty_selects_one_optimized_design_per_output(self) -> None:
        """The Bayesian workflow initializes, optimizes each output, updates, and traces."""

        mapping = RecordingMapping(two_performance_outputs=True)

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del rng
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        def deviation(samples: FloatArray, columns: int) -> FloatArray:
            self.assertEqual(columns, 2)
            return np.column_stack((samples[:, 0] + 1.0, 2.0 - samples[:, 0]))

        def optimizer(
            acquisition: Callable[[FloatArray], FloatArray],
            box: Box,
            starts: FloatArray,
            rng: np.random.Generator,
        ) -> FloatArray:
            del acquisition, box, rng
            return starts.copy()

        result = train_bayesian_uncertainty(
            mapping,
            self.box,
            iterations=1,
            number_initial_evaluations=2,
            model_factory=lambda: StubSurrogate(deviation_function=deviation),
            allow_repeated_evaluations=True,
            batch_size=3,
            initial_sampling_function=sampler,
            sampling_function=sampler,
            optimizer=optimizer,
            rng=np.random.default_rng(2),
        )
        self.assertEqual(len(result.iterations), 1)
        self.assertEqual(len(result.iterations[0].selections), 2)
        self.assertIsNone(result.iterations[0].model_before_update)
        self.assertIsNone(result.iterations[0].model_parameters_before_update)
        self.assertIs(result.options.snapshot_policy.mode, SnapshotMode.METRICS_ONLY)
        np.testing.assert_allclose(
            result.iterations[0].evaluated_designs, [[1.0], [0.0]], rtol=1e-12, atol=1e-12
        )
        self.assertEqual(result.design_samples.shape, (4, 1))
        np.testing.assert_allclose(
            np.sort(np.concatenate(mapping.calls)[:, 0]),
            [0.0, 0.0, 1.0, 1.0],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result.measures, [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "batch_size"):
            BayesianUncertaintyOptions(batch_size=0)

    def test_bayesian_uncertainty_can_opt_into_model_snapshots(self) -> None:
        """Model snapshots are retained only when the caller explicitly opts in.

        Snapshots are independent saved copies of model state.
        """

        initial = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del rng
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        result = train_bayesian_uncertainty(
            RecordingMapping(),
            self.box,
            iterations=1,
            initial_model=initial,
            batch_size=2,
            sampling_function=sampler,
            optimizer=lambda acquisition, box, starts, rng: starts.copy(),
            save_models=True,
            logging_level="off",
        )
        snapshot = result.iterations[0].model_before_update
        self.assertIsNotNone(snapshot)
        self.assertIsNot(snapshot, result.model)
        assert snapshot is not None
        np.testing.assert_allclose(snapshot.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
        self.assertTrue(result.options.save_models)
        self.assertIs(result.options.snapshot_policy.mode, SnapshotMode.FULL_MODELS)

    def test_bayesian_snapshot_cadence_retains_checkpoints_and_final_iteration(self) -> None:
        """Bayesian checkpoints follow cadence and retain the off-cadence final model.

        Cadence is the interval between the indicated kinds of training rounds.
        Checkpoints save model-state copies at selected training rounds.
        """

        initial = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del rng
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        result = train_bayesian_uncertainty(
            RecordingMapping(),
            self.box,
            iterations=3,
            initial_model=initial,
            batch_size=2,
            allow_repeated_evaluations=True,
            sampling_function=sampler,
            optimizer=lambda acquisition, box, starts, rng: starts.copy(),
            snapshot_policy=ActiveLearningSnapshotPolicy(
                SnapshotMode.CHECKPOINTS,
                cadence=2,
            ),
            logging_level="off",
        )
        self.assertEqual(
            [record.model_before_update is not None for record in result.iterations],
            [False, True, True],
        )
        self.assertTrue(
            all(record.model_parameters_before_update is None for record in result.iterations)
        )
        self.assertFalse(result.options.save_models)
        self.assertIs(result.options.snapshot_policy.mode, SnapshotMode.CHECKPOINTS)

    def test_bayesian_uncertainty_resumes_initial_model_without_mapping_initialization(
        self,
    ) -> None:
        """A fitted initial model bypasses initial sampling and evaluation."""

        mapping = RecordingMapping()
        initial = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
        result = train_bayesian_uncertainty(
            mapping,
            self.box,
            iterations=0,
            initial_model=initial,
        )
        np.testing.assert_allclose(
            result.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(result.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            result.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12
        )
        self.assertEqual(len(mapping.calls), 0)
        self.assertEqual(result.initial_designs.shape, (0, 1))

    def test_bayesian_uncertainty_logging_level_controls_emitted_records(self) -> None:
        """logging_level controls the training workflow's diagnostic output."""

        mapping = RecordingMapping()
        initial = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))

        with self.assertLogs("designopt.surrogate.active_learning", level="INFO"):
            train_bayesian_uncertainty(
                mapping,
                self.box,
                iterations=0,
                initial_model=initial,
                logging_level="info",
            )
        with self.assertNoLogs("designopt.surrogate.active_learning", level="INFO"):
            train_bayesian_uncertainty(
                mapping,
                self.box,
                iterations=0,
                initial_model=initial,
                logging_level=None,
            )

    def test_svm_active_learning_supports_options_retry_and_traces_without_sklearn(self) -> None:
        """Injected classifier training receives new samples after duplicate rejection."""

        mapping = RecordingMapping()
        observed_training_options: (
            tuple[Mapping[str, object] | None, Mapping[str, object] | None] | None
        ) = None

        def trainer(
            designs: FloatArray,
            labels: BoolArray,
            two_options: Mapping[str, object] | None,
            one_options: Mapping[str, object] | None,
        ) -> StubClassifier:
            nonlocal observed_training_options
            observed_training_options = (two_options, one_options)
            return StubClassifier(designs.copy(), labels.copy())

        def initial_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del box, rng
            assert count == 2
            return np.array([[0.2], [0.8]])

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del box, rng
            if count == 2:
                return np.array([[0.2], [0.8]])
            output = np.full((count, 1), 0.2)
            output[-1, 0] = 0.49
            return output

        result = train_svm_active(
            mapping,
            self.box,
            0.5,
            1.0,
            iterations=1,
            number_initial_evaluations=2,
            classifier_trainer=trainer,
            two_class_options={"C": 4.0},
            one_class_options={"nu": 0.1},
            candidate_count=2,
            initial_sampling_function=initial_sampler,
            sampling_function=sampler,
            duplicate_retry_multiplier=10,
            rng=np.random.default_rng(3),
        )
        self.assertTrue(result.iterations[0].used_duplicate_retry)
        np.testing.assert_allclose(
            result.iterations[0].evaluated_designs, [[0.49]], rtol=1e-12, atol=1e-12
        )
        self.assertEqual(result.design_samples.shape, (3, 1))
        self.assertIsNotNone(observed_training_options)
        assert observed_training_options is not None
        self.assertEqual(observed_training_options[0], {"C": 4.0})
        self.assertEqual(observed_training_options[1], {"nu": 0.1})
        self.assertEqual(result.iterations[0].mapping_metadata, {"designs": [[0.49]]})
        np.testing.assert_allclose(result.iterations[0].performance, [[0.49]], atol=1e-12)
        np.testing.assert_allclose(result.iterations[0].physical_feasibility, [[0.51]], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "number_new_samples"):
            SvmActiveLearningOptions(number_new_samples_per_iteration=0)

    def test_svm_active_learning_logging_level_controls_emitted_records(self) -> None:
        """logging_level controls the training workflow's diagnostic output."""

        mapping = RecordingMapping()

        def trainer(
            designs: FloatArray,
            labels: BoolArray,
            two_options: Mapping[str, object] | None,
            one_options: Mapping[str, object] | None,
        ) -> StubClassifier:
            del two_options, one_options
            return StubClassifier(designs.copy(), labels.copy())

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del box, rng
            return np.full((count, 1), 0.2)

        with self.assertLogs("designopt.surrogate.classification", level="INFO"):
            train_svm_active(
                mapping,
                self.box,
                0.5,
                1.0,
                iterations=1,
                number_initial_evaluations=2,
                classifier_trainer=trainer,
                candidate_count=2,
                initial_sampling_function=sampler,
                sampling_function=sampler,
                logging_level="info",
                rng=np.random.default_rng(4),
            )
        with self.assertNoLogs("designopt.surrogate.classification", level="INFO"):
            train_svm_active(
                mapping,
                self.box,
                0.5,
                1.0,
                iterations=1,
                number_initial_evaluations=2,
                classifier_trainer=trainer,
                candidate_count=2,
                initial_sampling_function=sampler,
                sampling_function=sampler,
                logging_level=None,
                rng=np.random.default_rng(4),
            )

    def test_uncertainty_score_search_records_checked_multioutput(self) -> None:
        """Checked classifications agree although the two predicted outputs are swapped.

        Each output uses the interval [0, 0.6], whose width supplies the normalization divisor.
        A positive deficit means a violated limit; each deficit uses the nearer active limit.
        At x=0.25, the swapped predictions have deficits 0.25 and -5/12.
        Shared limits and symmetric scoring preserve combined labels and scores after the swap.
        The five-row pool fits the evaluation budget, so every candidate is checked.
        NoErrorsObserved applies to those rows; it does not certify the continuous domain.
        """

        model = StubSurrogate(
            mean_function=lambda samples, columns: np.column_stack(
                (1.0 - samples[:, 0], samples[:, 0])
            )
        ).fit(
            np.array([[0.0], [1.0]]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
        )
        mapping = RecordingMapping(two_performance_outputs=True)
        seen_boxes: list[Box] = []

        def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
            del rng
            seen_boxes.append(box)
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        result = find_uncertainty_score(
            mapping,
            model,
            np.array([0.0, 0.0]),
            np.array([0.6, 0.6]),
            sampling_function=sampler,
            number_candidate_samples=5,
            evaluation_batch_size=3,
        )
        self.assertIsNone(result.threshold)
        self.assertEqual(result.status, "NoErrorsObserved")
        self.assertTrue(seen_boxes)
        for box in seen_boxes:
            np.testing.assert_allclose(box.as_array(), [[0.0], [1.0]], atol=1e-12)
        self.assertGreaterEqual(len(result.iterations), 1)
        ordered = np.argsort(result.candidate_designs[:, 0])
        np.testing.assert_allclose(
            result.candidate_designs[ordered, 0], [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-12
        )
        np.testing.assert_allclose(
            result.predicted_deficit[ordered],
            [
                [2.0 / 3.0, 0.0],
                [0.25, -5.0 / 12.0],
                [-1.0 / 6.0, -1.0 / 6.0],
                [-5.0 / 12.0, 0.25],
                [0.0, 2.0 / 3.0],
            ],
            atol=1e-12,
        )
        np.testing.assert_allclose(result.evaluated_score, result.predicted_score, atol=1e-12)
        np.testing.assert_array_equal(result.evaluated_label, result.predicted_label)
        self.assertEqual(result.iterations[0].evaluated_score.ndim, 1)
        with self.assertRaisesRegex(ValueError, "number_candidate_samples"):
            find_uncertainty_score(mapping, model, 0.0, 1.0, number_candidate_samples=0)

    def test_low_level_sampling_callbacks_receive_all_option_mappings(self) -> None:
        """Verify random, ray, acquisition, and optimizer callbacks receive their configured option
        mappings.

        Acquisition is a score used to choose the next expensive evaluation.
        """

        calls: list[tuple[str, int]] = []

        def sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
            *,
            sample_token: int,
        ) -> FloatArray:
            del rng
            calls.append(("sample", sample_token))
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        def selector(
            available: int,
            count: int,
            rng: np.random.Generator,
            *,
            selector_token: int,
        ) -> NDArray[np.int64]:
            del available, rng
            calls.append(("selector", selector_token))
            return np.zeros(count, dtype=np.int64)

        def directions(
            count: int,
            dimension: int,
            rng: np.random.Generator,
            *,
            direction_token: int,
        ) -> FloatArray:
            del rng
            calls.append(("direction", direction_token))
            return np.ones((count, dimension))

        sample_limit_random(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            5,
            sampling_function=sampler,
            sampling_options={"sample_token": 11},
        )
        sample_limit_line_search(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            1,
            initial_point_selector=selector,
            initial_point_selection_options={"selector_token": 13},
            direction_sampling_function=directions,
            direction_sampling_options={"direction_token": 17},
        )

        def acquisition(
            prediction: Prediction,
            lower: FloatArray,
            upper: FloatArray,
            factor: float,
            *,
            acquisition_token: int,
        ) -> FloatArray:
            del lower, upper, factor
            calls.append(("acquisition", acquisition_token))
            return prediction.mean[:, 0]

        def optimizer(
            objective: Callable[[FloatArray], FloatArray],
            box: Box,
            start: FloatArray,
            constraint: Callable[[FloatArray], FloatArray] | None,
            rng: np.random.Generator,
            *,
            optimizer_token: int,
        ) -> tuple[FloatArray, float]:
            del box, constraint, rng
            calls.append(("optimizer", optimizer_token))
            return start.copy(), -float(objective(start[None, :])[0])

        selected = sample_limit_optimal_acquisition(
            self.model,
            self.box,
            0,
            0.25,
            0.75,
            {"ExplorationFactor": 2.0},
            sampling_function=sampler,
            sampling_options={"sample_token": 19},
            batch_trial_size=2,
            acquisition_function=acquisition,
            acquisition_options={"acquisition_token": 23},
            optimizer=optimizer,
            optimizer_options={"optimizer_token": 29},
        )
        self.assertIn(("sample", 11), calls)
        self.assertIn(("selector", 13), calls)
        self.assertIn(("direction", 17), calls)
        self.assertIn(("sample", 19), calls)
        self.assertIn(("acquisition", 23), calls)
        self.assertIn(("optimizer", 29), calls)
        self.assertEqual(selected.shape, (1, 1))
        self.assertTrue(np.all(selected >= self.box.lower))
        self.assertTrue(np.all(selected <= self.box.upper))

    def test_training_and_validation_callbacks_receive_option_mappings(self) -> None:
        """Gaussian process and support-vector machine workflows forward options to their callbacks.
        Uncertainty validation does the same.

        Support vectors are selected training points that define the fitted support-
        vector machine boundary.
        """

        calls: list[tuple[str, int]] = []
        mapping = RecordingMapping()

        def model_factory(*, model_token: int) -> StubSurrogate:
            calls.append(("model", model_token))
            return StubSurrogate()

        def sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
            *,
            sample_token: int,
        ) -> FloatArray:
            del rng
            calls.append(("sample", sample_token))
            return np.linspace(box.lower[0], box.upper[0], count)[:, None]

        def optimizer(
            acquisition: Callable[[FloatArray], FloatArray],
            box: Box,
            starts: FloatArray,
            rng: np.random.Generator,
            *,
            optimizer_token: int,
        ) -> FloatArray:
            del acquisition, box, rng
            calls.append(("optimizer", optimizer_token))
            return starts.copy()

        train_bayesian_uncertainty(
            mapping,
            self.box,
            iterations=1,
            number_initial_evaluations=2,
            model_factory=model_factory,
            model_options={"model_token": 31},
            batch_size=2,
            initial_sampling_function=sampler,
            initial_sampling_options={"sample_token": 37},
            sampling_function=sampler,
            sampling_options={"sample_token": 41},
            optimizer=optimizer,
            optimizer_options={"optimizer_token": 43},
        )

        def trainer(
            designs: FloatArray,
            labels: BoolArray,
            two_options: Mapping[str, object] | None,
            one_options: Mapping[str, object] | None,
        ) -> StubClassifier:
            del two_options, one_options
            return StubClassifier(designs.copy(), labels.copy())

        train_svm_active(
            mapping,
            self.box,
            0.0,
            1.0,
            iterations=1,
            number_initial_evaluations=2,
            classifier_trainer=trainer,
            candidate_count=3,
            initial_sampling_function=sampler,
            initial_sampling_options={"sample_token": 47},
            sampling_function=sampler,
            sampling_options={"sample_token": 53},
        )
        find_uncertainty_score(
            mapping,
            self.model,
            0.0,
            1.0,
            sampling_function=sampler,
            sampling_options={"sample_token": 59},
            number_candidate_samples=5,
            evaluation_batch_size=1,
        )
        for expected in (
            ("model", 31),
            ("sample", 37),
            ("sample", 41),
            ("optimizer", 43),
            ("sample", 47),
            ("sample", 53),
            ("sample", 59),
        ):
            self.assertIn(expected, calls)

    def test_top_down_matches_individual_limit_and_supplemental_exploration_cadence(self) -> None:
        """Split limits and exploration cover every requested response region."""

        requests: list[CandidateRequest] = []

        def strategy(request: CandidateRequest) -> CandidateSelection:
            requests.append(request)
            if request.mode is CandidateMode.LIMIT:
                value = 0.75 if request.region_lower is None else 0.25
            elif request.region_lower is None:
                value = 0.9
            elif request.region_upper is None:
                value = 0.1
            else:
                value = 0.5
            return CandidateSelection(np.array([[value]]), np.array([1.0]))

        result = train_top_down(
            StubSurrogate,
            lambda designs: designs.copy(),
            np.array([[0.4]]),
            self.box,
            lower_limits=0.2,
            upper_limits=0.8,
            iterations=2,
            limit_strategy=strategy,
            exploration_strategy=strategy,
            individual_limit_cadence=1,
            pure_exploration_cadence=1,
            acquisition_parameters_initial=2,
            acquisition_parameters_update_function=lambda current, iteration: (
                current + 10 * iteration
            ),
        )
        np.testing.assert_allclose(
            np.sort(result.iterations[0].selected_designs[:, 0]),
            [0.1, 0.25, 0.5, 0.75, 0.9],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result.iterations[0].selected_measures,
            result.iterations[0].selected_designs,
            atol=1e-12,
        )
        self.assertEqual(result.iterations[1].selected_designs.shape, (0, 1))
        self.assertEqual(result.iterations[1].skipped_repeated_evaluations, 5)
        requested_regions = {
            (request.mode, request.region_lower, request.region_upper) for request in requests
        }
        self.assertTrue(
            {
                (CandidateMode.LIMIT, None, 0.8),
                (CandidateMode.LIMIT, 0.2, None),
                (CandidateMode.EXPLORATION, 0.2, 0.8),
                (CandidateMode.EXPLORATION, None, 0.8),
                (CandidateMode.EXPLORATION, 0.2, None),
            }
            <= requested_regions
        )
        self.assertEqual([record.acquisition_parameters for record in result.iterations], [2, 22])

    def test_snapshot_policy_retention_is_exact_bounded_and_bool_compatible(self) -> None:
        """Verify parameter, periodic checkpoint, final, and full-model retention policies.

        A checkpoint saves a model-state copy at selected training rounds.
        """

        with self.assertRaisesRegex(ValueError, "parameter_snapshotter"):
            ActiveLearningSnapshotPolicy(SnapshotMode.PARAMETERS)
        with self.assertRaisesRegex(ValueError, "cadence"):
            ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=0)
        no_final = ActiveLearningSnapshotPolicy(
            SnapshotMode.CHECKPOINTS,
            cadence=2,
            retain_final=False,
        )
        self.assertEqual(
            [index for index in range(1, 6) if no_final.retains_iteration(index, 5)],
            [2, 4],
        )

        def strategy(request: CandidateRequest) -> CandidateSelection:
            value = float(request.iteration) / 10.0
            return CandidateSelection(np.array([[value]]), np.array([1.0]))

        def training_rows(model: object) -> object:
            assert isinstance(model, StubSurrogate)
            assert model.design_samples is not None
            rows = model.design_samples.shape[0]
            return {"training_rows": rows}

        parameter_result = train_top_down(
            StubSurrogate,
            lambda designs: designs.copy(),
            np.array([[0.0]]),
            self.box,
            lower_limits=0.0,
            upper_limits=1.0,
            iterations=5,
            limit_strategy=strategy,
            individual_limit_cadence=1,
            snapshot_policy=ActiveLearningSnapshotPolicy(
                SnapshotMode.PARAMETERS,
                cadence=2,
                parameter_snapshotter=training_rows,
            ),
        )
        self.assertTrue(
            all(record.model_before_update is None for record in parameter_result.iterations)
        )
        self.assertEqual(
            [
                None
                if record.model_parameters_before_update is None
                else record.model_parameters_before_update["training_rows"]
                for record in parameter_result.iterations
            ],
            [None, 2, None, 4, 5],
        )

        checkpoint_result = train_top_down(
            StubSurrogate,
            lambda designs: designs.copy(),
            np.array([[0.0]]),
            self.box,
            lower_limits=0.0,
            upper_limits=1.0,
            iterations=5,
            limit_strategy=strategy,
            individual_limit_cadence=1,
            snapshot_policy=ActiveLearningSnapshotPolicy(
                SnapshotMode.CHECKPOINTS,
                cadence=2,
            ),
        )
        snapshots = [record.model_before_update for record in checkpoint_result.iterations]
        self.assertEqual(
            [snapshot is not None for snapshot in snapshots], [False, True, False, True, True]
        )
        self.assertEqual(
            [
                None
                if snapshot is None or snapshot.design_samples is None
                else snapshot.design_samples.shape[0]
                for snapshot in snapshots
            ],
            [None, 2, None, 4, 5],
        )
        self.assertFalse(checkpoint_result.save_models)

        legacy = train_top_down(
            StubSurrogate,
            lambda designs: designs.copy(),
            np.array([[0.0]]),
            self.box,
            iterations=3,
            individual_limit_cadence=None,
            save_models=True,
        )
        self.assertTrue(all(record.model_before_update is not None for record in legacy.iterations))
        self.assertTrue(legacy.save_models)
        self.assertIs(legacy.snapshot_policy.mode, SnapshotMode.FULL_MODELS)

    def test_top_down_mapping_reads_an_empty_output_group_as_no_columns(self) -> None:
        def mapping(designs: FloatArray) -> tuple[FloatArray, list[float]]:
            return designs[:, :1], []

        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.2,
            0.8,
            model_type="point-prediction",
            model_factory=StubSurrogate,
            number_initial_evaluations=2,
            iterations=0,
            initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.75]]),
            logging_level="off",
            rng=np.random.default_rng(0),
        )
        assert result.initial_performance is not None
        assert result.initial_physical_feasibility is not None
        np.testing.assert_allclose(result.initial_performance, [[0.25], [0.75]], atol=1e-12)
        self.assertEqual(result.initial_physical_feasibility.shape, (2, 0))

    def test_top_down_mapping_reads_a_vector_for_one_design_as_one_row(self) -> None:
        def mapping(designs: FloatArray) -> tuple[FloatArray, None]:
            return np.array([designs[0, 0], 1.0 - designs[0, 0]]), None

        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.2,
            0.8,
            model_type="point-prediction",
            model_factory=StubSurrogate,
            number_initial_evaluations=1,
            iterations=0,
            initial_sampling_function=lambda box, count, rng: np.array([[0.25]]),
            logging_level="off",
            rng=np.random.default_rng(0),
        )
        assert result.initial_performance is not None
        np.testing.assert_allclose(result.initial_performance, [[0.25, 0.75]], atol=1e-12)

    def test_top_down_mapping_facade_initializes_forwards_options_and_traces_mapping(
        self,
    ) -> None:
        """Verify the high-level mapping workflow initializes observations and forwards callback
        options.
        """

        mapping = RecordingMapping()
        model_options_seen: list[Mapping[str, object]] = []
        sampler_options_seen: list[Mapping[str, object]] = []

        def model_factory(**options: object) -> StubSurrogate:
            model_options_seen.append(options)
            return StubSurrogate()

        def initial_sampler(
            box: Box,
            count: int,
            rng: np.random.Generator,
            *,
            marker: int,
        ) -> FloatArray:
            del rng
            self.assertEqual(marker, 3)
            self.assertEqual(count, 4)
            np.testing.assert_allclose(box.as_array(), [[0.4], [0.4]], rtol=1e-12, atol=1e-12)
            return np.full((count, 1), 0.4)

        def limit_sampler(
            model: StubSurrogate,
            design_space: Box,
            measure_index: int,
            lower_limit: object,
            upper_limit: object,
            acquisition_parameters: object,
            *,
            rng: np.random.Generator | None,
            common_token: int,
            limit_token: int,
        ) -> FloatArray:
            del model, design_space, rng
            self.assertEqual(measure_index, 0)
            self.assertEqual((lower_limit, upper_limit), (0.2, 0.8))
            self.assertEqual(acquisition_parameters, 5)
            sampler_options_seen.append({"common_token": common_token, "limit_token": limit_token})
            return np.array([[0.5]])

        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.2,
            0.8,
            model_type="point-prediction",
            model_factory=model_factory,
            model_options={"constructor_token": 9},
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=4,
            measure_choice="physical-feasibility",
            iterations=1,
            individual_limit_cadence=2,
            acquisition_parameters_initial=5,
            initial_sampling_function=initial_sampler,
            initial_sampling_options={"marker": 3},
            sampling_limits_function=limit_sampler,
            sampling_common_options={"common_token": 7},
            sampling_limits_options={"limit_token": 11},
            logging_level="off",
            rng=np.random.default_rng(6),
        )
        self.assertIn({"constructor_token": 9}, model_options_seen)
        self.assertIn({"common_token": 7, "limit_token": 11}, sampler_options_seen)
        np.testing.assert_allclose(result.initial_designs, [[0.4]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.initial_performance, [[0.4]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            result.initial_physical_feasibility, [[0.6]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(result.measures, [[0.6], [0.5]])
        self.assertEqual(result.measure_choice, "physical-feasibility")
        self.assertEqual(result.model_type, "point-prediction")
        self.assertEqual(result.iterations[0].mapping_metadata, {"designs": [[0.5]]})
        np.testing.assert_allclose(
            result.iterations[0].performance, [[0.5]], rtol=1e-12, atol=1e-12
        )

    def test_point_prediction_route_with_its_default_model_fits_the_limit_contour(self) -> None:
        """The response x**2 + y**2 equals the upper limit 0.5 on the circle of radius sqrt(0.5).

        The default cascade network stops at its iteration limit on this route.
        The tolerance is 10% of the limit band width.
        """

        def response(designs: FloatArray) -> FloatArray:
            return (designs[:, 0] ** 2 + designs[:, 1] ** 2)[:, None]

        result = train_top_down_mapping(
            response,
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
            0.0,
            0.5,
            model_type="point-prediction",
            logging_level="off",
            rng=np.random.default_rng(0),
        )
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        circle = np.sqrt(0.5) * np.column_stack((np.cos(angles), np.sin(angles)))
        self.assertEqual(result.stop_reason, "iterations_completed")
        np.testing.assert_allclose(result.model.predict(circle).mean, 0.5, atol=0.05)

    def test_top_down_mapping_resume_update_options_and_empty_sampling(self) -> None:
        """Verify resumed training, acquisition-update keyword options, and iterations with no
        candidates.

        Acquisition is a score used to choose the next expensive evaluation.
        """

        resumed_mapping = RecordingMapping()
        initial = StubSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
        resumed = train_top_down_mapping(
            resumed_mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.2,
            0.8,
            model_type="point-prediction",
            initial_model=initial,
            iterations=0,
            logging_level="off",
        )
        np.testing.assert_allclose(
            resumed.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(resumed.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            resumed.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12
        )
        self.assertEqual(resumed_mapping.calls, [])
        self.assertEqual(resumed.initial_designs.shape, (0, 1))

        mapping = RecordingMapping()

        def sampler(
            model: StubSurrogate,
            design_space: Box,
            measure_index: int,
            lower_limit: object,
            upper_limit: object,
            acquisition_parameters: object,
            *,
            rng: np.random.Generator | None,
        ) -> FloatArray:
            del model, design_space, measure_index, lower_limit, upper_limit, rng
            return np.array([[float(acquisition_parameters) / 100.0]])

        updated = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.0,
            1.0,
            model_type="point-prediction",
            model_factory=StubSurrogate,
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=1,
            iterations=2,
            individual_limit_cadence=3,
            acquisition_parameters_initial=2,
            acquisition_parameters_update_function=(
                lambda current, iteration, step: current + step * iteration
            ),
            acquisition_parameters_update_options={"step": 10},
            sampling_limits_function=sampler,
            logging_level="off",
        )
        self.assertEqual(
            [record.acquisition_parameters for record in updated.iterations],
            [2, 22],
        )

        empty_mapping = RecordingMapping()
        empty = train_top_down_mapping(
            empty_mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.0,
            1.0,
            model_type="point-prediction",
            model_factory=StubSurrogate,
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=1,
            iterations=1,
            sampling_limits_function=lambda *args, **kwargs: np.empty((0, 1)),
            logging_level="off",
        )
        np.testing.assert_allclose(np.concatenate(empty_mapping.calls), [[0.4]], atol=1e-12)
        np.testing.assert_allclose(empty.design_samples, [[0.4]], atol=1e-12)
        np.testing.assert_allclose(empty.measures, [[0.4]], atol=1e-12)
        self.assertEqual(empty.iterations[0].selected_designs.shape, (0, 1))

    def test_top_down_mapping_deduplicates_all_sampling_batches(self) -> None:
        """Repeated regional proposals retain one evaluation per distinct design."""

        mapping = RecordingMapping()

        def limit_sampler(
            model: StubSurrogate,
            design_space: Box,
            measure_index: int,
            lower_limit: object,
            upper_limit: object,
            acquisition_parameters: object,
            *,
            rng: np.random.Generator | None,
        ) -> FloatArray:
            del model, design_space, measure_index, acquisition_parameters, rng
            if lower_limit is None:
                return np.array([[0.75], [0.5], [0.75]])
            return np.array([[0.25], [0.5]])

        def exploration_sampler(
            model: StubSurrogate,
            design_space: Box,
            measure_index: int,
            lower_limit: object,
            upper_limit: object,
            acquisition_parameters: object,
            *,
            rng: np.random.Generator | None,
        ) -> FloatArray:
            del model, design_space, measure_index, acquisition_parameters, rng
            if lower_limit is None:
                return np.array([[0.9], [0.6]])
            if upper_limit is None:
                return np.array([[0.1], [0.6]])
            return np.array([[0.5], [0.6]])

        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0.2,
            0.8,
            model_type="point-prediction",
            model_factory=StubSurrogate,
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=1,
            iterations=1,
            individual_limit_cadence=1,
            pure_exploration_cadence=1,
            sampling_limits_function=limit_sampler,
            sampling_exploration_function=exploration_sampler,
            logging_level="off",
        )
        record = result.iterations[0]
        np.testing.assert_allclose(
            np.sort(record.selected_designs[:, 0]), [0.1, 0.25, 0.5, 0.6, 0.75, 0.9], atol=1e-12
        )
        np.testing.assert_allclose(
            np.sort(np.concatenate(mapping.calls)[:, 0]),
            [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9],
            atol=1e-12,
        )
        np.testing.assert_allclose(record.selected_measures, record.selected_designs, atol=1e-12)
        np.testing.assert_allclose(record.performance, record.selected_designs, atol=1e-12)
        np.testing.assert_allclose(
            record.physical_feasibility, 1.0 - record.selected_designs, atol=1e-12
        )

    def test_top_down_progress_plot_renders_model_boundaries_and_sample_sets(self) -> None:
        """The retained coordinate model has vertical limits and distinct sample sets."""

        design_space = Box(np.zeros(2), np.ones(2))

        def strategy(request: CandidateRequest) -> CandidateSelection:
            del request
            return CandidateSelection(np.array([[0.5, 0.5]]), np.array([1.0]))

        result = train_top_down(
            StubSurrogate,
            lambda designs: np.sum(designs, axis=1, keepdims=True),
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            design_space,
            lower_limits=0.25,
            upper_limits=0.75,
            iterations=1,
            limit_strategy=strategy,
            individual_limit_cadence=2,
            save_models=True,
        )
        figures = plot_top_down_iteration_progress(
            result,
            interpolation_points=8,
            training_options={"gid": "training"},
            evaluated_options={"gid": "selected"},
        )
        self.assertTrue(figures)
        for figure in figures:
            collections = [artist for axis in figure.axes for artist in axis.collections]
            for identifier, expected in (
                ("training", [[0.0, 0.0], [1.0, 1.0]]),
                ("selected", [[0.5, 0.5]]),
            ):
                artist = next(item for item in collections if item.get_gid() == identifier)
                np.testing.assert_allclose(artist.get_offsets(), expected, atol=1e-12)
            contours = [item for item in collections if isinstance(item, QuadContourSet)]
            for limit in (0.25, 0.75):
                contour = next(item for item in contours if np.isclose(item.levels[0], limit))
                vertices = np.vstack([path.vertices for path in contour.get_paths()])
                self.assertGreater(vertices.shape[0], 0)
                np.testing.assert_allclose(vertices[:, 0], limit, atol=1e-12)
                np.testing.assert_allclose(
                    [vertices[:, 1].min(), vertices[:, 1].max()], [0.0, 1.0], atol=1e-12
                )

    def test_top_down_progress_plot_requires_explicit_model_snapshots(self) -> None:
        """Progress plotting explains how to opt into its memory-heavy history."""

        design_space = Box(np.zeros(2), np.ones(2))

        def strategy(request: CandidateRequest) -> CandidateSelection:
            del request
            return CandidateSelection(np.array([[0.5, 0.5]]), np.array([1.0]))

        result = train_top_down(
            StubSurrogate,
            lambda designs: np.sum(designs, axis=1, keepdims=True),
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            design_space,
            lower_limits=0.5,
            upper_limits=1.5,
            iterations=1,
            limit_strategy=strategy,
            individual_limit_cadence=2,
        )
        self.assertIsNone(result.iterations[0].model_before_update)
        self.assertIsNone(result.iterations[0].model_parameters_before_update)
        self.assertIs(result.snapshot_policy.mode, SnapshotMode.METRICS_ONLY)
        with self.assertRaisesRegex(ValueError, "save_models=True"):
            plot_top_down_iteration_progress(result, interpolation_points=8)


if __name__ == "__main__":
    unittest.main()
