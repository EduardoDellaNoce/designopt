# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test selective design-space projections and their plots.

A projection samples designs in a box around the solution box and labels each design by its
deficits. Each plot shows one pair of design variables. Inactive requirements are neutral, and
explicit model rejection stays visible in the labels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Never

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from designoptpy.core import DeficitScoringPolicy, DesignEvaluation, MappingResult
from designoptpy.core.geometry import Box
from designoptpy.core.plotting.style import BAD_COLOR, NEUTRAL_COLOR, darker_color
from designoptpy.sso._projection import classify_projection_evaluation
from designoptpy.sso.models import ProjectionEvaluation
from designoptpy.sso.plotting import (
    SelectiveProjectionPlotResult,
    evaluate_selective_projection,
    plot_projection,
    plot_selective_projection,
)
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


@pytest.mark.parametrize("physical_required", [False, True])
@pytest.mark.parametrize("retain_full_evidence", [False, True])
def test_projection_legend_names_the_complete_valid_design_rule(
    physical_required: bool, retain_full_evidence: bool
) -> None:
    """Describe satisfied designs by the requirements present in the evaluated problem.

    Parameters
    ----------
    physical_required : bool
        True includes one physical feasibility requirement. False has none.
    retain_full_evidence : bool
        True retains all deficit arrays. False keeps compact projection diagnostics.

    Returns
    -------
    None
        Assertions protect the distinction between good performance and a valid design.

    Notes
    -----
    Regression: A good label must not describe the full valid-design category when
    physical feasibility requirements also exist. Rendering reuses evaluated evidence.
    """
    evaluator = ProjectionEvaluator() if physical_required else BatchEvaluator()
    box = Box([-1.0, -1.0], [1.0, 1.0])
    (projection,) = evaluate_selective_projection(
        evaluator,
        box,
        box,
        number_samples=2,
        sampling_method=lambda box, count, rng: np.zeros((count, box.dimension)),
        retain_full_evidence=retain_full_evidence,
    )
    figure, axes = plt.subplots()
    try:
        plot_projection(axes, projection)
        labels = axes.get_legend_handles_labels()[1]
        assert ("valid design" if physical_required else "good design") in labels
    finally:
        plt.close(figure)


class ProjectionEvaluator:
    """Return two performance requirements and one physical requirement."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Use each coordinate as a requirement deficit.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            First two coordinate columns as performance deficits and the first column as
            physical deficits, with one row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """

        return DesignEvaluation(samples[:, :2], samples[:, :1])


class ProjectionMapping:
    """Return measures so the plotting interface must apply supplied limits."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Expose the first coordinate as performance and physical measures.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        MappingResult
            Separate performance and physical measure matrices, with no extra mapping metadata.
        """

        return MappingResult(samples[:, :1], samples[:, :1], None)


class BatchEvaluator:
    """Evaluate a unit-circle performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance deficits and no physical requirements.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column sum(samples**2, axis=1) - 1 and an empty physical matrix,
            with one row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """

        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 1.0,
            np.empty((samples.shape[0], 0)),
        )


def _analytic(samples: np.ndarray) -> DesignEvaluation:
    """Return deficits from a weighted sum plus a constant, with distinct raw values for each
    sample.

    Parameters
    ----------
    samples : numpy.ndarray
        Finite real design matrix with one design per row.

    Returns
    -------
    DesignEvaluation
        One performance column x - 0.5, no physical requirements, and metadata
        performance_measure = 2*x + 3, where x is coordinate zero.

    Notes
    -----
    A weighted sum plus a constant is an affine map. Its known relation between raw values
    and deficits supplies an analytic reference.

    Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
    physical matrix means no physical requirements. Positive infinity marks model rejection.
    """
    raw = 2 * samples[:, :1] + 3
    return DesignEvaluation(
        samples[:, :1] - 0.5, np.empty((len(samples), 0)), {"performance_measure": raw}
    )


def test_cross_pair_batches_keep_the_projection_evidence_with_fewer_calls() -> None:
    """Batches across pairs give the per-pair samples, labels, and scores in fewer calls.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three variables give three pairs of 40 rows. With the worst-violation marker, the
    default sampler draws the same rows in the same order in both modes, and the
    row-independent model gives the same deficits. A batch size of 100 rows then needs two
    calls across pairs instead of three calls, one per pair.

    Regression: Cross-pair batching changes projection evidence or still calls the model once
    per pair.
    """

    class Model:
        """Count calls and return a sphere deficit and a linear physical deficit."""

        def __init__(self) -> None:
            """Start the call counter at zero.

            Returns
            -------
            None
                No return value.
            """
            self.calls = 0

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return sum(x**2) - 0.5 and x0 - 0.4 for each row.

            Parameters
            ----------
            samples : numpy.ndarray, shape (n, 3)
                Finite design rows.

            Returns
            -------
            DesignEvaluation
                One performance and one physical column per row.
            """
            self.calls += 1
            return DesignEvaluation(
                np.sum(samples**2, axis=1, keepdims=True) - 0.5, samples[:, :1] - 0.4
            )

    results = {}
    calls = {}
    for batch in (False, True):
        model = Model()
        results[batch] = evaluate_selective_projection(
            model,
            Box(-0.5 * np.ones(3), 0.5 * np.ones(3)),
            Box(-np.ones(3), np.ones(3)),
            number_samples=40,
            maximum_evaluation_batch_size=100,
            rng=5,
            batch_across_pairs=batch,
        )
        calls[batch] = model.calls
    assert calls == {False: 3, True: 2}
    for single, batched in zip(results[False], results[True], strict=True):
        assert batched.dimensions == single.dimensions
        np.testing.assert_array_equal(batched.samples, single.samples)
        np.testing.assert_array_equal(batched.score, single.score)
        np.testing.assert_array_equal(batched.is_good, single.is_good)
        np.testing.assert_array_equal(batched.is_feasible, single.is_feasible)
        np.testing.assert_array_equal(batched.requirement_violated, single.requirement_violated)


@pytest.mark.parametrize("dimension", [3, 4])
def test_cross_pair_batches_retain_the_combined_metadata_once(dimension: int) -> None:
    """All pairs share one snapshot of the combined metadata, so its rows are kept once.

    Parameters
    ----------
    dimension : int
        Number of design variables. Three and four variables give three and six pairs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents every pair from keeping its own copy of the combined metadata,
    which made the retained metadata rows grow with the square of the pair count.

    The model metadata has one ``performance_measure`` row per evaluated design. The
    distinct retained source snapshots must hold each evaluated row once. Each pair must
    also keep the measure rows of its own samples.
    """
    box = Box(np.zeros(dimension), np.ones(dimension))
    projections = evaluate_selective_projection(
        _analytic, box, box, number_samples=4, rng=3, batch_across_pairs=True
    )
    sources = {
        id(source): source
        for source in (
            projection.evaluation_metadata["source_evaluation_metadata"]
            for projection in projections
        )
    }
    retained_rows = sum(len(source.metadata["performance_measure"]) for source in sources.values())
    assert retained_rows == 4 * len(projections)
    for projection in projections:
        np.testing.assert_array_equal(
            projection.performance_measure, 2 * projection.samples[:, :1] + 3
        )


def test_cross_pair_batches_keep_the_rows_of_a_sampler_that_reuses_its_buffer() -> None:
    """Keep the rows of each pair when a custom sampler fills one output buffer again.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents cross-pair batching from keeping the sampler buffer until the last
    sampler call, so that every pair holds and labels the rows of the last pair.

    The sampler fills the same ``(4, 3)`` buffer with 0.3, 0.4, and then 0.5. The deficit is
    the first coordinate minus 0.45, so only the first two pairs are good.
    """
    buffer = np.empty((4, 3))
    values = iter((0.3, 0.4, 0.5))

    def sampler(bounds: Box, number: int, rng: np.random.Generator) -> np.ndarray:
        """Fill the one buffer with the next value and return it."""
        buffer[:] = next(values)
        return buffer

    box = Box(np.zeros(3), np.ones(3))
    projections = evaluate_selective_projection(
        lambda samples: DesignEvaluation(samples[:, :1] - 0.45, np.empty((len(samples), 0))),
        box,
        box,
        number_samples=4,
        rng=1,
        sampling_method=sampler,
        batch_across_pairs=True,
    )
    for projection, value in zip(projections, (0.3, 0.4, 0.5), strict=True):
        np.testing.assert_array_equal(projection.samples, np.full((4, 3), value))
        np.testing.assert_array_equal(projection.is_good, np.full(4, value < 0.45))


def test_cross_pair_batches_score_each_pair_with_its_own_rows() -> None:
    """A scorer that depends on the rows it receives gives the same scores in both modes.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents cross-pair batching from passing the rows of all pairs to one
    scorer call, which changes the scores of a custom scorer.

    Every row violates its one requirement by 1. The scorer divides each violation by the
    sum over its rows. Two rows per pair therefore give the score 0.5 for each row.
    """

    def violated(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 and no physical requirements for each row.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite design rows.

        Returns
        -------
        DesignEvaluation
            One performance column of ones and an empty physical matrix.
        """
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def share_of_rows(deficits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return each violation divided by the sum of the violations of the received rows.

        Parameters
        ----------
        deficits : numpy.ndarray
            Nonnegative violations of the bad rows, one row per design.
        weights : numpy.ndarray
            One weight per requirement. Unused by this scorer.

        Returns
        -------
        numpy.ndarray
            One score per received row.
        """
        del weights
        return deficits[:, 0] / deficits[:, 0].sum()

    box = Box(np.zeros(3), np.ones(3))
    for batch in (False, True):
        projections = evaluate_selective_projection(
            violated,
            box,
            box,
            number_samples=2,
            rng=1,
            performance_scoring=DeficitScoringPolicy(score_bad=share_of_rows),
            batch_across_pairs=batch,
        )
        assert len(projections) == 3
        for projection in projections:
            np.testing.assert_array_equal(projection.score, [0.5, 0.5])


@pytest.mark.parametrize("batch_across_pairs", [False, True])
@pytest.mark.parametrize("dimension, desired_pairs", [(3, ()), (1, None)])
def test_empty_pair_selection_returns_no_projections(
    batch_across_pairs: bool, dimension: int, desired_pairs: tuple[tuple[int, int], ...] | None
) -> None:
    """An empty pair selection returns an empty tuple in both batching modes.

    Parameters
    ----------
    batch_across_pairs : bool
        Whether evaluator batches can span pairs.
    dimension : int
        Number of design variables.
    desired_pairs : tuple of tuple of int or None
        An explicit empty selection, or ``None`` for all pairs of one variable, which are none.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents cross-pair batching from raising ``ValueError`` when it evaluates
    an empty combined sample matrix.
    """
    box = Box(np.zeros(dimension), np.ones(dimension))
    assert (
        evaluate_selective_projection(
            BatchEvaluator(),
            box,
            box,
            desired_pairs=desired_pairs,
            batch_across_pairs=batch_across_pairs,
        )
        == ()
    )


def test_invalid_projection_layout_fails_before_evaluation() -> None:
    """Invalid layout controls never trigger expensive model work.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid layouts from triggering model evaluation.
    """

    def evaluate(samples: np.ndarray) -> Never:
        """Fail if invalid layout reaches the model boundary.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("evaluator should not run")

    with pytest.raises(ValueError, match="plot_grid"):
        plot_selective_projection(
            evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), plot_grid=(0, 1)
        )
    with pytest.raises(ValueError, match="axes"):
        plot_selective_projection(evaluate, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), axes=[])


def test_invalid_projection_scoring_policy_rejects_before_evaluator_work() -> None:
    """A malformed scoring supplied function or object is diagnosed at the public boundary.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents invalid scoring policies from reaching evaluator work.
    """

    class Evaluator:
        """Reject any evaluation caused by invalid scoring configuration."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if an invalid scoring policy reaches evaluator work.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError("unexpected evaluation")

    with pytest.raises(TypeError, match="performance_scoring"):
        evaluate_selective_projection(
            Evaluator(), Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), performance_scoring={}
        )


def test_selective_projection_rejects_sampling_options_without_a_sampler() -> None:
    """Sampler options without a sampler raise before any sample reaches the evaluator.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    The uniform default draw takes no keywords, so the option ``value`` would change nothing.
    The public selective-projection route draws through the same sampling step as the X-Ray
    session, so it raises the same ``ValueError`` before the evaluator runs.

    Regression: the public selective-projection route ignores the options.
    """

    def evaluate(samples: np.ndarray) -> Never:
        """Fail if a sample reaches the model.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("evaluator should not run")

    box = Box([0, 0], [1, 1])
    with pytest.raises(ValueError, match="sampling_options requires sampling_method"):
        evaluate_selective_projection(evaluate, box, box, sampling_options={"value": 0.2}, rng=0)


def test_projection_rejects_complex_sampler_output_without_discarding_imaginary_data() -> None:
    """The public sampler boundary preserves the real design input and result rules before
    evaluation.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents complex sample values from silently losing their imaginary parts.
    """

    class Evaluator:
        """Reject evaluator work for an invalid sampled design."""

        def evaluate(self, samples: np.ndarray) -> Never:
            """Fail if complex output is silently coerced and reaches evaluation.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            Never
                No return value. This controlled callback always raises the stated exception.
            """
            raise AssertionError("unexpected evaluation")

    def sampler(box: Box, number_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Return a controlled complex with one sample per row design batch.

        Parameters
        ----------
        box : Box
            Finite box defining the coordinate bounds of the controlled geometry.
        number_samples : int
            Nonnegative requested sample count, or a literal cell value in workbook fixtures.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.

        Returns
        -------
        numpy.ndarray
            Design matrix whose rows and coordinate values follow the controlled sampling rule
            stated above.
        """
        return np.full((number_samples, box.dimension), 0.5 + 0j)

    with pytest.raises(ValueError, match="real"):
        evaluate_selective_projection(
            Evaluator(),
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            sampling_method=sampler,
            number_samples=2,
        )


def test_custom_sampler_and_active_status_control_projection_labels() -> None:
    """Sampler results and the performance mask control the labels; physical stays mandatory.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom sampling or active masks from changing mandatory physical checks.

    Every sample is 0.2, so the physical deficit 0.2 is a violation, and only the second
    performance column, with deficit 0.2, takes part in the performance label.
    """

    def sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        value: float,
    ) -> np.ndarray:
        """Return count three-variable rows with the configured constant coordinate value.

        Parameters
        ----------
        box : Box
            Finite box defining the coordinate bounds of the controlled geometry.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        value : float
            Controlled numeric value or deliberately malformed input supplied by pytest.

        Returns
        -------
        numpy.ndarray
            Design matrix whose rows and coordinate values follow the controlled sampling rule
            stated above.
        """
        del rng
        assert box.dimension == 3
        return np.full((count, 3), value)

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 2),),
        number_samples=5,
        sampling_method=sampler,
        sampling_options={"value": 0.2},
        performance_active=np.array([False, True]),
        marker_colors_criterion="worst",
        rng=np.random.default_rng(2),
    )

    np.testing.assert_allclose(projection.samples, 0.2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(projection.is_good, False)
    np.testing.assert_array_equal(projection.is_feasible, False)
    np.testing.assert_array_equal(projection.requirement_violated, 2)


def test_positive_physical_deficit_always_gives_an_infeasible_row() -> None:
    """A finite physical deficit of 0.5 is a violation even when no performance column is
    active.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents disabled performance columns from masking physical violations.
    """

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return one disabled performance violation and one physical violation of 0.5.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to one and one physical column equal to 0.5, with one
            row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        count = len(samples)
        return DesignEvaluation(np.ones((count, 1)), np.full((count, 1), 0.5))

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(
        evaluate, box, box, number_samples=2, performance_active=[False]
    )
    np.testing.assert_array_equal(projection.is_good, True)
    np.testing.assert_array_equal(projection.is_feasible, False)
    np.testing.assert_array_equal(projection.model_rejected, False)
    np.testing.assert_allclose(projection.physical_feasibility_deficit, 0.5, atol=1e-12)


def test_projection_sampler_receives_the_generator_as_third_positional_argument() -> None:
    """A custom sampler gets the projection box, the row count, and the caller's generator.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom samplers from losing their positional random generator argument.
    """

    def sampler(box: Box, count: int, rng: np.random.Generator, /) -> np.ndarray:
        """Draw count uniform designs from the supplied box using the positional generator.

        Parameters
        ----------
        box : Box
            Finite box defining the coordinate bounds of the controlled geometry.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow.

        Returns
        -------
        numpy.ndarray
            Design matrix whose rows and coordinate values follow the controlled sampling rule
            stated above.
        """
        return box.lower + rng.uniform(size=(count, box.dimension)) * (box.upper - box.lower)

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 2),),
        number_samples=6,
        sampling_method=sampler,
        rng=np.random.default_rng(4),
    )
    assert projection.samples.shape == (6, 3)
    assert np.all(np.abs(projection.samples[:, [0, 2]]) <= 1.0)
    assert np.all(np.abs(projection.samples[:, 1]) <= 0.25)


def test_selective_projection_preserves_controlled_points() -> None:
    """Selective projections render independently controlled two-dimensional points.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents rendering from moving or dropping controlled projection points.
    """

    result = plot_selective_projection(
        BatchEvaluator(),
        Box(-np.full(2, 0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=2,
        sampling_method=lambda box, count, rng, **options: np.array([[-0.2, -0.2], [0.2, 0.2]]),
        rng=np.random.default_rng(6),
    )
    projection_figure, projections = result.figure, result.projections
    assert len(projections) == 1
    np.testing.assert_allclose(projections[0].samples, [[-0.2, -0.2], [0.2, 0.2]], atol=1e-12)
    offsets = np.concatenate(
        [
            np.asarray(artist.get_offsets())
            for axes in projection_figure.axes
            for artist in axes.collections
            if hasattr(artist, "get_offsets") and artist.get_offsets().size
        ]
    )
    expected = np.array([[-0.2, -0.2], [0.2, 0.2]])
    matches = np.all(
        np.isclose(offsets[:, None, :], expected[None, :, :], rtol=0, atol=1e-12), axis=2
    )
    assert np.all(matches.any(axis=0))
    assert np.all(matches.any(axis=1))
    plt.close(projection_figure)


def test_bottom_up_mapping_requires_and_applies_measure_limits() -> None:
    """Direct mapping inputs apply supplied performance and physical measure limits.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents mapping measure limits from being omitted or mixed between groups.
    """

    solution = Box(np.full(2, -0.25), np.full(2, 0.25))
    design = Box(-np.ones(2), np.ones(2))
    with np.testing.assert_raises_regex(ValueError, "performance measure limits"):
        evaluate_selective_projection(
            ProjectionMapping(),
            solution,
            design,
            desired_pairs=((0, 1),),
            number_samples=4,
        )

    (projection,) = evaluate_selective_projection(
        ProjectionMapping(),
        solution,
        design,
        desired_pairs=((0, 1),),
        number_samples=2,
        sampling_method=lambda box, count, rng, **options: np.array([[0.25, 0.0], [0.75, 0.0]]),
        performance_measure_lower_limit=-np.inf,
        performance_measure_upper_limit=0.5,
        physical_feasibility_lower_limit=0.0,
        physical_feasibility_upper_limit=1.0,
    )
    np.testing.assert_array_equal(projection.is_good, [True, False])
    np.testing.assert_array_equal(projection.is_feasible, True)
    np.testing.assert_allclose(projection.performance_measure, [[0.25], [0.75]], atol=1e-12)
    np.testing.assert_allclose(
        projection.physical_feasibility_measure, [[0.25], [0.75]], atol=1e-12
    )
    np.testing.assert_allclose(projection.performance_deficit, [[-0.5], [0.5]], atol=1e-12)
    np.testing.assert_allclose(
        projection.physical_feasibility_deficit, [[-0.25], [-0.25]], atol=1e-12
    )
    assert projection.performance_deficit is not None
    assert projection.physical_feasibility_deficit is not None
    assert projection.performance_active is not None
    for array in (
        projection.samples,
        projection.performance_measure,
        projection.performance_deficit,
        projection.performance_active,
    ):
        assert array is not None
        assert not array.flags.writeable


def test_projection_scores_obey_inactive_requirement_masks() -> None:
    """Inactive violations cannot contradict the returned goodness and score.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inactive requirements from producing contradictory goodness and scores.
    """

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return an otherwise violated performance requirement.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to +1 and an empty physical matrix, with one row per
            design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    (projection,) = evaluate_selective_projection(
        evaluate,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=[False],
    )
    assert np.all(projection.is_good)
    assert np.all(projection.score <= 0)


@pytest.mark.parametrize(
    "performance,physical,mask,expected",
    [
        ([[-3, -12]], [[-5, -20]], [True, False], -3.0),
        ([[0, -12]], [[-5, -20]], [True, False], 0.0),
        ([[-3, -12]], [[-5, -20]], [False, False], -1.0),
    ],
)
def test_projection_masks_preserve_active_margins_and_raw_deficits(
    performance: list[list[float]], physical: list[list[float]], mask: list[bool], expected: float
) -> None:
    """Inactive performance requirements are neutral while the raw deficits survive.

    Parameters
    ----------
    performance : list
        Controlled row of signed performance deficits, repeated for every sampled design.
    physical : list
        Controlled row of physical feasibility deficits, repeated for every sampled design.
    mask : list
        Boolean active-performance mask with one entry per performance requirement.
    expected : float
        Analytically expected scalar, coordinate values, or score for this parameterized
        case.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents masking from losing active margins or overwriting raw deficits.
    """

    class Evaluator:
        """Return controlled requirements in two output columns independent of random samples."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Repeat the controlled requirement row for each sample.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                The captured performance and physical rows repeated len(samples) times, preserving
                their original requirement widths.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.repeat(performance, len(samples), axis=0),
                np.repeat(physical, len(samples), axis=0),
            )

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=mask,
    )
    np.testing.assert_allclose(projection.score, [expected, expected], atol=1e-12)
    assert np.all(projection.is_good) and np.all(projection.is_feasible)
    np.testing.assert_allclose(
        projection.performance_deficit, np.repeat(performance, 2, axis=0), atol=1e-12
    )
    np.testing.assert_allclose(
        projection.physical_feasibility_deficit, np.repeat(physical, 2, axis=0), atol=1e-12
    )


def test_projection_scoring_policy_changes_score_and_preserves_violation_identity() -> None:
    """A custom scoring policy ranks active deficits while labels remain requirement-derived.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom ranking from changing requirement labels or violation identity.
    """

    class Evaluator:
        """Supply one violated requirement and one disabled requirement column."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a hand-controlled active violation independent of samples.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                Performance columns [2, 100] repeated for each design and a zero-column physical
                matrix.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(
                np.tile([2.0, 100.0], (len(samples), 1)), np.empty((len(samples), 0))
            )

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=[True, False],
        performance_scoring=DeficitScoringPolicy(deficit_weight=3),
    )
    np.testing.assert_allclose(projection.score, [6, 6], atol=1e-12)
    assert not np.any(projection.is_good)
    assert np.all(projection.requirement_violated == 1)


@pytest.mark.parametrize("size", [0, 1])
def test_projection_empty_and_fully_disabled_channels_keep_neutral_score(size: int) -> None:
    """Absent or fully disabled performance requirements keep the neutral good score -1.

    Parameters
    ----------
    size : int
        Performance width: zero for no requirements or one for a disabled requirement.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents absent or disabled performance channels from losing the neutral score.
    """

    class Evaluator:
        """Expose zero or one disabled performance violation and no physical requirement."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a controlled performance-deficit column and an empty physical array.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row.

            Returns
            -------
            DesignEvaluation
                Performance matrix of shape (len(samples), size), filled with nine, and a physical
                matrix of shape (len(samples), 0).

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation(np.full((len(samples), size), 9.0), np.empty((len(samples), 0)))

    (projection,) = evaluate_selective_projection(
        Evaluator(),
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=2,
        performance_active=np.zeros(size, dtype=bool),
    )
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)
    assert np.all(projection.is_good) and np.all(projection.is_feasible)


@pytest.mark.parametrize("retain_full_evidence", [False, True])
@pytest.mark.parametrize("marker_colors_criterion", ["worst", "random"])
def test_inactive_requirements_preserve_explicit_model_rejection(
    retain_full_evidence: bool, marker_colors_criterion: Literal["worst", "random"]
) -> None:
    """Both deficit groups retain rejection while a finite masked performance violation is
    neutral.

    Parameters
    ----------
    retain_full_evidence : bool
        Whether to retain full design and evaluator arrays in the projection result.
    marker_colors_criterion : Literal['worst', 'random']
        Policy for selecting requirement colors: worst or random.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents inactive masks from hiding explicit model rejection.

    The third row has the finite physical deficit 2, which stays a violation: physical
    feasibility has no mask.
    """

    class Evaluator:
        """Return independent performance and physical rejection in controlled rows."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return three row-aligned observations with one finite masked violation.

            Parameters
            ----------
            samples : numpy.ndarray
                Finite real design matrix with one design per row. Unused by this callback.

            Returns
            -------
            DesignEvaluation
                Three performance rows [inf, -1, 2] and physical rows [-1, inf, 2], each in one
                requirement column. This fixture expects exactly three input rows.

            Notes
            -----
            Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
            physical matrix means no physical requirements. Positive infinity marks model rejection.
            """
            return DesignEvaluation([[np.inf], [-1.0], [2.0]], [[-1.0], [np.inf], [2.0]])

    box = Box([0, 0], [1, 1])
    points = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]])
    (projection,) = evaluate_selective_projection(
        Evaluator(),
        box,
        box,
        number_samples=3,
        sampling_method=lambda *args, **kwargs: points,
        performance_active=[False],
        retain_full_evidence=retain_full_evidence,
        marker_colors_criterion=marker_colors_criterion,
    )
    np.testing.assert_array_equal(projection.is_good, [False, True, True])
    np.testing.assert_array_equal(projection.is_feasible, [True, False, False])
    np.testing.assert_array_equal(projection.model_rejected, [True, True, False])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0, 0])
    assert np.isposinf(projection.score[0])
    np.testing.assert_allclose(projection.score[1:], [-1, -1], atol=1e-12)

    figure = Figure()
    try:
        axes = figure.subplots()
        artists = plot_projection(axes, projection)
        rendered = np.concatenate([np.asarray(artist.get_offsets()) for artist in artists])
        # Tolerant row matching allows a different artist grouping or rendering order.
        matches = np.all(
            np.isclose(rendered[:, None, :], points[None, :, :], rtol=0, atol=1e-12), axis=2
        )
        assert matches.any(axis=0).all()
        assert matches.any(axis=1).all()
    finally:
        figure.clear()


def test_rejected_physical_prediction_has_no_ordinary_requirement_category() -> None:
    """A physical ``+inf`` rejection makes the row infeasible and adds no violation index.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents rejected physical predictions from receiving ordinary violation indices.
    """

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Reject the physical prediction of every controlled design.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 and one physical column equal to +inf, with one
            row per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        count = len(samples)
        return DesignEvaluation(-np.ones((count, 1)), np.full((count, 1), np.inf))

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(evaluate, box, box, number_samples=2)
    assert np.all(projection.model_rejected)
    assert np.all(projection.is_good)
    assert not np.any(projection.is_feasible)
    assert np.all(projection.requirement_violated == 0)
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)


@pytest.mark.parametrize("retain_full_evidence", [False, True])
def test_projection_draws_model_rejection_as_its_own_category(
    retain_full_evidence: bool,
) -> None:
    """Draw physical failure as red rings and model rejection as a separate category.

    Parameters
    ----------
    retain_full_evidence : bool
        Whether to retain full design and evaluator arrays in the projection result.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents rendering from merging model rejection with physical infeasibility.

    A finite positive physical deficit proves violation. An infinite performance deficit
    rejects that model result while the separate physical deficit still satisfies its
    requirement. The rejected row therefore gets its own artist in the rejection color, not
    the red rings of physical infeasibility.
    """
    points = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return good, performance-bad, physically infeasible, and model-rejected observations.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row. Unused by this callback.

        Returns
        -------
        DesignEvaluation
            Four fixed performance rows [-1, 1, -1, inf] and physical rows [-1, -1, 1, -1], each
            in one column. This fixture expects four input rows.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation([[-1.0], [1.0], [-1.0], [np.inf]], [[-1.0], [-1.0], [1.0], [-1.0]])

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(
        evaluator,
        box,
        box,
        number_samples=4,
        sampling_method=lambda *args, **kwargs: points,
        retain_full_evidence=retain_full_evidence,
    )
    np.testing.assert_array_equal(projection.is_good, [True, False, True, False])
    np.testing.assert_array_equal(projection.is_feasible, [True, True, False, True])
    np.testing.assert_array_equal(projection.model_rejected, [False, False, False, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 1, 0, 0])

    figure = Figure()
    try:
        artists = plot_projection(figure.subplots(), projection)
        row_groups: list[tuple[np.ndarray, np.ndarray]] = []
        for artist in artists:
            offsets = np.asarray(artist.get_offsets())
            matches = np.all(
                np.isclose(offsets[:, None, :], points[None, :, :], rtol=0, atol=1e-12), axis=2
            )
            assert matches.any(axis=1).all()
            # An open ring carries its color on the edge, a filled marker on the face.
            colors = artist.get_facecolors()
            row_groups.append(
                (matches.any(axis=0), colors if len(colors) else artist.get_edgecolors())
            )
        expected_groups = {
            "infeasible": ([False, False, True, False], (*darker_color(BAD_COLOR, 0.75), 1.0)),
            "rejected": ([False, False, False, True], to_rgba(NEUTRAL_COLOR)),
        }
        for membership_expected, color in expected_groups.values():
            matching = [
                colors
                for membership, colors in row_groups
                if np.array_equal(membership, membership_expected)
            ]
            assert len(matching) == 1
            np.testing.assert_allclose(matching[0], [color], rtol=0, atol=1e-12)
        for expected in ([True, False, False, False], [False, True, False, False]):
            assert any(np.array_equal(membership, expected) for membership, _ in row_groups)
    finally:
        figure.clear()


class _RejectingEvaluator:
    """Return one ordinary performance column and reject two regions with ``+inf``."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Reject x below 0.1, and y above 0.8 as an out-of-range surrogate does.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Performance x - 0.5, replaced by +inf when x < 0.1 or y > 0.8. Physical measure
            y - 0.9. Each is one column per design.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        ordinary = samples[:, :1] - 0.5
        ordinary[(samples[:, 0] < 0.1) | (samples[:, 1] > 0.8)] = np.inf
        return DesignEvaluation(ordinary, samples[:, 1:2] - 0.9)


def _controlled_rows(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return good, ordinary-violation, and two rejected rows.

    Parameters
    ----------
    box : Box
        Finite box defining the coordinate bounds of the controlled geometry. Unused by this
        callback.
    count : int
        Nonnegative requested row count or positive grid resolution.
    rng : numpy.random.Generator
        Local NumPy random number generator supplied by the workflow. Unused by this
        callback.

    Returns
    -------
    numpy.ndarray
        First count rows of the four fixed two-variable designs; fewer than count rows exist
        when count exceeds four.
    """
    del box, rng
    return np.array([[0.3, 0.5], [0.7, 0.5], [0.05, 0.5], [0.3, 0.85]])[:count]


@pytest.mark.parametrize("route", ["plotting", "xray"])
def test_controlled_projection_rows_receive_the_documented_rejection_labels(route: str) -> None:
    """A ``+inf`` deficit rejects a row without a violation index.

    Parameters
    ----------
    route : str
        Public workflow callable or route selected by pytest for the same behavior.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents general and X-Ray projection routes from disagreeing on rejection labels.

    The general projection and the X-Ray session label the same controlled rows. The rows
    are good, an ordinary violation, an explicit rejection, and an out-of-range rejection.
    """
    solution, design = Box([0.25, 0.25], [0.75, 0.75]), Box([0.0, 0.0], [1.0, 1.0])
    if route == "plotting":
        (projection,) = evaluate_selective_projection(
            _RejectingEvaluator(),
            solution,
            design,
            number_samples=4,
            sampling_method=_controlled_rows,
        )
    else:
        domain = XRayDomain(
            _RejectingEvaluator(),
            (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
            (QuantityOfInterest("q", upper=1),),
            number_samples_per_plot=4,
            sampling_method=_controlled_rows,
        )
        (projection,) = (
            XRaySession(domain).compute_projections(rng=np.random.default_rng(5)).projections
        )
    np.testing.assert_allclose(
        projection.samples, [[0.3, 0.5], [0.7, 0.5], [0.05, 0.5], [0.3, 0.85]], atol=1e-12
    )
    np.testing.assert_array_equal(projection.model_rejected, [False, False, True, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 1, 0, 0])
    np.testing.assert_array_equal(projection.is_good, [True, False, False, False])


def test_projection_plot_exposes_requirement_colors_intervals_and_navigation() -> None:
    """Projection rendering applies requirement-specific colors and supplied plot controls.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents plot controls from losing requirement colors, labels, or navigation state.
    """

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=3,
        sampling_method=lambda box, count, rng, **options: np.array(
            [[0.5, -0.5], [-0.5, 0.5], [-0.5, -0.5]]
        ),
        rng=np.random.default_rng(3),
    )
    figure, axes = plt.subplots()
    artists = plot_projection(
        axes,
        projection,
        axes_labels=("first", "second"),
        requirement_colors=("red", "blue"),
        interval_options={"alpha": 0.4},
        axis_label_options={"fontsize": 9},
        fix_navigation=True,
    )

    assert artists
    assert axes.get_xlabel() == "first"
    assert axes.get_ylabel() == "second"
    assert not axes.get_navigate()
    assert axes.xaxis.label.get_fontsize() == pytest.approx(9, abs=1e-12)
    assert axes.yaxis.label.get_fontsize() == pytest.approx(9, abs=1e-12)
    point_colors = {}
    for collection in axes.collections:
        # A filled mark carries its color on the face, an open mark on the edge.
        colors = collection.get_facecolors()
        if not len(colors):
            colors = collection.get_edgecolors()
        if hasattr(collection, "get_offsets") and len(colors):
            for index, point in enumerate(collection.get_offsets()):
                point_colors[tuple(point)] = colors[0 if len(colors) == 1 else index]
    np.testing.assert_allclose(point_colors[(0.5, -0.5)], to_rgba("red"), atol=1e-12)
    np.testing.assert_allclose(point_colors[(-0.5, 0.5)], to_rgba("blue"), atol=1e-12)
    attached = (*axes.lines, *axes.patches, *axes.collections)
    assert all(artist in attached for artist in artists)
    assert any(artist.get_alpha() == pytest.approx(0.4, abs=1e-12) for artist in attached)
    plt.close(figure)


def test_selective_projection_preserves_shared_axes_labels_from_options() -> None:
    """User labels supplied via projection_options survive the generic fallback.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents generic axis labels from overwriting shared caller-supplied labels.
    """

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(4),
        projection_options={"axes_labels": ("shared x", "shared y")},
    )
    figure, projections = result.figure, result.projections
    axes = figure.axes
    assert len(projections) == 2
    for subplot in axes:
        assert subplot.get_xlabel() == "shared x"
        assert subplot.get_ylabel() == "shared y"
    plt.close(figure)


def test_selective_projection_slices_per_pair_axes_labels() -> None:
    """Each variable pair receives its corresponding design-variable labels.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents variable-pair plots from receiving another pair's axis labels.
    """

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=np.random.default_rng(5),
        axes_labels=("var 0", "var 1", "var 2"),
        columns=2,
    )
    figure, projections = result.figure, result.projections
    assert len(projections) == 2
    first_axes, second_axes = figure.axes[0], figure.axes[1]
    assert first_axes.get_xlabel() == "var 0"
    assert first_axes.get_ylabel() == "var 1"
    assert second_axes.get_xlabel() == "var 0"
    assert second_axes.get_ylabel() == "var 2"
    plt.close(figure)


def test_selective_projection_defaults_to_generic_labels_when_unset() -> None:
    """Without any caller-supplied labels the one-based x_i fallback still applies.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents unset labels from producing indistinguishable or missing axes.
    """

    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=5,
        rng=np.random.default_rng(6),
    )
    figure, projections = result.figure, result.projections
    assert len(projections) == 1
    (subplot,) = figure.axes
    assert subplot.has_data()
    # One-based variable names, as in the other DesignOptPy figures: x_1 and x_2.
    assert "1" in subplot.get_xlabel()
    assert "2" in subplot.get_ylabel()
    assert subplot.get_xlabel() != subplot.get_ylabel()
    plt.close(figure)


def test_selective_projection_reuses_axes_and_returns_provenance() -> None:
    """Caller-owned layouts and initial random number generator (RNG) state remain available
    for composition.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents reused layouts from losing ownership or initial generator provenance.
    """

    figure, axes = plt.subplots(1, 2)
    generator = np.random.default_rng(23)
    initial_state = generator.bit_generator.state
    result = plot_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 1), (0, 2)),
        number_samples=5,
        rng=generator,
        axes=axes,
        plot_grid=(1, 2),
    )

    assert isinstance(result, SelectiveProjectionPlotResult)
    assert result.figure is figure
    assert result.axes == tuple(axes)
    assert result.initial_rng_state == initial_state
    assert result.plot_options["plot_grid"] == (1, 2)
    plt.close(figure)


def test_selective_projection_provenance_replays_cross_pair_batches() -> None:
    """The returned generator state and evaluation options repeat a batched random-marker plot.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ``evaluation_options`` from omitting ``batch_across_pairs``, and a
    recorded initial generator state that does not repeat the samples and the random markers
    of the plot.

    Every row violates both requirements, so the random marker criterion draws from the
    marker stream for every row. That stream derives from the recorded initial state.
    """

    def violated_twice(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 for two requirements and no physical requirements.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite design rows.

        Returns
        -------
        DesignEvaluation
            Two performance columns of ones and an empty physical matrix.
        """
        return DesignEvaluation(np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    box = Box(np.zeros(3), np.ones(3))
    result = plot_selective_projection(
        violated_twice,
        box,
        box,
        number_samples=5,
        rng=7,
        marker_colors_criterion="random",
        batch_across_pairs=True,
    )
    try:
        generator = np.random.default_rng()
        generator.bit_generator.state = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in result.initial_rng_state.items()
        }
        replayed = evaluate_selective_projection(
            violated_twice, box, box, rng=generator, **result.evaluation_options
        )
    finally:
        plt.close(result.figure)
    assert len(replayed) == 3
    for original, again in zip(result.projections, replayed, strict=True):
        np.testing.assert_array_equal(again.samples, original.samples)
        np.testing.assert_array_equal(again.requirement_violated, original.requirement_violated)


def test_random_markers_leave_the_projection_samples_unchanged() -> None:
    """Random markers keep the samples of the worst criterion and the per-pair markers.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Three variables give three pairs of five samples each, drawn with the seed 7. Every row
    violates both performance requirements by 1, so the random criterion draws one marker for
    every row, and the worst criterion draws nothing. The random markers come from a stream
    that derives from the seed without advancing the sampling generator, so both criteria
    give the same samples in every pair. The marker stream visits the pairs in pair order
    with and without ``batch_across_pairs``, so both evaluation orders give the same samples
    and the same markers. The fifteen random markers select both requirements.

    Regression: Random markers that advance the sampling stream, so that the samples of later
    pairs depend on the marker criterion and the markers depend on ``batch_across_pairs``.
    """

    def violated_twice(samples: np.ndarray) -> DesignEvaluation:
        """Return a violation of 1 for two requirements and no physical requirements.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite design rows.

        Returns
        -------
        DesignEvaluation
            Two performance columns of ones and an empty physical matrix.
        """
        return DesignEvaluation(np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    box = Box(np.zeros(3), np.ones(3))
    worst = evaluate_selective_projection(violated_twice, box, box, number_samples=5, rng=7)
    per_pair, batched = (
        evaluate_selective_projection(
            violated_twice,
            box,
            box,
            number_samples=5,
            rng=7,
            marker_colors_criterion="random",
            batch_across_pairs=batch,
        )
        for batch in (False, True)
    )
    assert len(worst) == len(per_pair) == len(batched) == 3
    for reference, random_pair, batched_pair in zip(worst, per_pair, batched, strict=True):
        np.testing.assert_array_equal(random_pair.samples, reference.samples)
        np.testing.assert_array_equal(batched_pair.samples, reference.samples)
        np.testing.assert_array_equal(
            batched_pair.requirement_violated, random_pair.requirement_violated
        )
    markers = np.concatenate([item.requirement_violated for item in per_pair])
    assert set(markers.tolist()) == {1, 2}


@pytest.mark.parametrize("batch_size", [1, 2, 7])
def test_affine_channels_are_chunk_invariant(batch_size: int) -> None:
    """Raw output arrays and deficits preserve their weighted-sum relation for different batch
    sizes.

    Parameters
    ----------
    batch_size : int
        Positive maximum evaluator batch size used to partition the same projection
        workload.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents evaluation chunk size from changing raw measures or deficit labels.
    """
    (projection,) = evaluate_selective_projection(
        _analytic,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=7,
        maximum_evaluation_batch_size=batch_size,
        rng=np.random.default_rng(12),
    )
    np.testing.assert_allclose(
        projection.performance_deficit, projection.samples[:, :1] - 0.5, atol=1e-12
    )
    np.testing.assert_allclose(
        projection.performance_measure, 2 * projection.samples[:, :1] + 3, atol=1e-12
    )
    np.testing.assert_array_equal(projection.is_good, projection.samples[:, 0] <= 0.5)


def test_canceling_raw_channel_rows_fail_before_aggregation() -> None:
    """Too few raw rows in one chunk cannot cancel extra rows in another.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents mismatched raw rows in separate chunks from canceling during aggregation.
    """

    def malformed(samples: np.ndarray) -> DesignEvaluation:
        """Emit mismatched raw rows whose total would otherwise look correct.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Performance x - 0.5 and no physical requirements. Metadata has one raw row for a
            two-row chunk, and two otherwise; it is deliberately misaligned.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        rows = 1 if len(samples) == 2 else 2
        return DesignEvaluation(
            samples[:, :1] - 0.5,
            np.empty((len(samples), 0)),
            {"performance_measure": np.zeros((rows, 1))},
        )

    with pytest.raises(ValueError, match="performance_measure"):
        evaluate_selective_projection(
            malformed,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=3,
            maximum_evaluation_batch_size=2,
        )


def test_projection_batches_keep_every_evaluator_metadata_field() -> None:
    """Batch size 1 keeps the custom uncertainty array of each of the three rows, in order.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents chunk aggregation from discarding custom evaluator metadata.
    """

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Return a custom metadata field that the projection has no concatenation rule for.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            Performance x - 0.5, no physical requirements, and metadata
            prediction_standard_deviation = 10*x, all aligned by design row.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        return DesignEvaluation(
            samples[:, :1] - 0.5,
            np.empty((len(samples), 0)),
            {"prediction_standard_deviation": 10 * samples[:, :1]},
        )

    (projection,) = evaluate_selective_projection(
        evaluate,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        number_samples=3,
        maximum_evaluation_batch_size=1,
        rng=np.random.default_rng(8),
    )
    metadata = projection.evaluation_metadata
    assert isinstance(metadata, Mapping)
    assert metadata["chunk_lengths"] == (1, 1, 1)
    batches = metadata["batch_metadata"]
    assert len(batches) == 3
    for row, batch in enumerate(batches):
        np.testing.assert_allclose(
            batch["prediction_standard_deviation"], 10 * projection.samples[row : row + 1, :1]
        )


@pytest.mark.parametrize("function", [evaluate_selective_projection, plot_selective_projection])
def test_projection_total_sample_cap_rejects_before_sampling(
    function: Callable[..., tuple[ProjectionEvaluation, ...] | SelectiveProjectionPlotResult],
) -> None:
    """Three pairs of 5 samples, 15 in total, exceed the cap 14 before any sample is drawn.

    Parameters
    ----------
    function : callable
        Projection evaluation or plotting entry point selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents oversized projection requests from sampling or creating figures.
    """

    def forbidden(*args: object, **kwargs: object) -> Never:
        """Fail if a rejected request reaches sampling or evaluation.

        Parameters
        ----------
        *args : object
            Positional arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.
        **kwargs : object
            Keyword arguments of the injected collaborator; their values are not used by this
            callback. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise AssertionError("a rejected request must not sample or evaluate")

    box = Box(np.zeros(3), np.ones(3))
    prior = set(plt.get_fignums())
    with pytest.raises(ValueError, match="maximum_total_samples"):
        function(
            forbidden,
            box,
            box,
            number_samples=5,
            maximum_total_samples=14,
            sampling_method=forbidden,
        )
    assert set(plt.get_fignums()) == prior


def test_reduced_evidence_is_honest_and_renders_nonfirst_pair() -> None:
    """Reduced samples carry only plotted coordinates and mark raw arrays unavailable.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents reduced evidence from claiming unavailable full-design result arrays.
    """
    result = plot_selective_projection(
        _analytic,
        Box([0, 10, 100], [1, 20, 200]),
        Box([0, 10, 100], [1, 20, 200]),
        desired_pairs=((1, 2),),
        number_samples=3,
        retain_full_evidence=False,
        maximum_evaluation_batch_size=1,
    )
    figure, projections = result.figure, result.projections
    try:
        (projection,) = projections
        assert projection.samples_are_projected
        assert projection.performance_measure is None
        assert projection.performance_deficit is None
        assert projection.evaluation_metadata is None
        assert np.all((projection.samples[:, 0] >= 10) & (projection.samples[:, 0] <= 20))
        assert np.all((projection.samples[:, 1] >= 100) & (projection.samples[:, 1] <= 200))
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_repeated_projection_export_preserves_existing_bytes(tmp_path: Path) -> None:
    """A second save into the same folder adds a numbered file and keeps the first file intact.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents repeated projection exports from overwriting existing image bytes.
    """

    def save() -> None:
        """Render and save one selective projection figure into the shared folder.

        No call-time inputs.

        No parameters.

        Returns
        -------
        None
            No return value.
        """
        plot_selective_projection(
            _analytic,
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=2,
            save_folder=tmp_path,
            save_options={"dpi": 50},
            close_after_saving=True,
        )

    save()
    (first,) = tmp_path.rglob("*.png")
    before = first.read_bytes()
    save()
    paths = tuple(tmp_path.rglob("*.png"))
    assert len(paths) == 2
    assert len({path.resolve() for path in paths}) == 2
    assert first.read_bytes() == before


@pytest.mark.parametrize("stage", ["evaluation", "render", "formatter", "save"])
def test_owned_projection_failure_releases_created_figure(stage: str, tmp_path: Path) -> None:
    """Evaluator, artist, formatter and save errors cannot leak a newly owned figure.

    Parameters
    ----------
    stage : str
        Injected failure stage selected by pytest.
    tmp_path : Path
        Pytest temporary directory. Workbook, table, or image fixtures stay inside this
        directory.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents failed owned projections from leaking their newly created figures.
    """
    prior = set(plt.get_fignums())

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return all-good rows unless the controlled evaluation fails.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One zero performance column and no physical requirements, with one row per design.
            The evaluation failure stage raises instead.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        if stage == "evaluation":
            raise RuntimeError("controlled evaluation failure")
        return DesignEvaluation(np.zeros((len(samples), 1)), np.empty((len(samples), 0)))

    def formatter(figure: Figure) -> Never:
        """Raise only at the formatting boundary.

        Parameters
        ----------
        figure : Figure
            Matplotlib figure supplied to the controlled formatter. Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise RuntimeError("controlled formatter failure")

    options: dict[str, Path | Callable[[Figure], None] | dict[str, str | dict[str, int]]] = {}
    if stage == "render":
        options["projection_options"] = {"valid_options": {"invalid_artist_option": 1}}
    elif stage == "formatter":
        options["figure_formatter"] = formatter
    elif stage == "save":
        options["save_folder"] = tmp_path
        options["save_options"] = {"formats": "unsupported"}
    try:
        with pytest.raises((RuntimeError, AttributeError, ValueError)):
            plot_selective_projection(
                evaluator, Box([0, 0], [1, 1]), Box([0, 0], [1, 1]), number_samples=2, **options
            )
        assert set(plt.get_fignums()) == prior
    finally:
        for number in set(plt.get_fignums()) - prior:
            plt.close(number)


def test_projection_formatter_failure_preserves_borrowed_figure() -> None:
    """Cleanup may release its own canvas while leaving a caller-owned canvas alive.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents formatter failure from closing a caller-owned figure.
    """
    figure = plt.figure()

    def formatter(target: Figure) -> Never:
        """Raise after rendering into the caller-supplied figure.

        Parameters
        ----------
        target : Figure
            Caller-owned Matplotlib figure supplied to the deliberately failing formatter.
            Unused by this callback.

        Returns
        -------
        Never
            No return value. This controlled callback always raises the stated exception.
        """
        raise RuntimeError("controlled formatter failure")

    try:
        with pytest.raises(RuntimeError):
            plot_selective_projection(
                _analytic,
                Box([0, 0], [1, 1]),
                Box([0, 0], [1, 1]),
                number_samples=2,
                figure=figure,
                figure_formatter=formatter,
            )
        assert plt.fignum_exists(figure.number)
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_random_marker_colors_keep_the_seeded_choice_of_one_draw_per_bad_row() -> None:
    """The random marker criterion keeps the seeded marker of one ``rng.choice`` per bad row.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Forty rows repeat four deficit patterns: two, zero, three, and one violated performance
    requirements. Each bad row gets one violated requirement, uniformly at random. A
    reference generator with the same seed draws one ``rng.choice`` over the violated
    columns of each bad row, in row order. The marker index is that column plus one, and zero
    for a good row.

    Regression: A random marker draw that changes the seeded marker colors or selects a
    satisfied requirement.
    """
    performance = np.array(
        [[1.0, -1.0, 2.0], [-1.0, -1.0, -1.0], [3.0, 4.0, 5.0], [-2.0, 0.5, -1.0]] * 10
    )
    result = classify_projection_evaluation(
        np.zeros((40, 2)),
        DesignEvaluation(performance, np.empty((40, 0))),
        np.random.default_rng(7),
        marker_colors_criterion="random",
    )
    reference = np.random.default_rng(7)
    expected = [
        int(reference.choice(np.flatnonzero(row > 0.0))) + 1 if np.any(row > 0.0) else 0
        for row in performance
    ]
    np.testing.assert_array_equal(result.requirement_violated, expected)
