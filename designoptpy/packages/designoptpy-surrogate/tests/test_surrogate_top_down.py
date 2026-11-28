# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test top-down active learning, its mapping facade, and its candidate strategies.

A coordinate model predicts each response equal to its design coordinate, so limit and
exploration regions have analytic members. Controlled strategies, samplers, and mappings
expose selected designs, forwarded options, and retained evaluation results.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Mapping
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    ActiveLearningSnapshotPolicy,
    CandidateMode,
    CandidateRequest,
    CandidateSelection,
    ExplorationCandidateStrategy,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    LinearSurrogate,
    PolynomialSurrogate,
    Prediction,
    SnapshotMode,
    TopDownActiveLearningResult,
    gaussian_straddle_acquisition,
    sample_limit_random,
    select_prediction,
    train_top_down,
    train_top_down_mapping,
)
from designoptpy.surrogate.model_protocols import MeasureSelection

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateSurrogate:
    """Retain observations and predict y = x in every output with unit uncertainty.

    Fit and update retain observations without learning a new prediction function.
    This isolates workflow updates from model-fitting accuracy.
    """

    def __init__(self) -> None:
        """Initialize empty retained designs and measures without numerical fitting.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.design_samples: FloatArray | None = None
        self.measures: FloatArray | None = None

    def fit(self, designs: FloatArray, measures: FloatArray) -> CoordinateSurrogate:
        """Retain the observations without numerical fitting.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        CoordinateSurrogate
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> CoordinateSurrogate:
        """Append newly evaluated rows to the retained observations.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        CoordinateSurrogate
            Append newly evaluated rows to the retained observations.
        """
        assert self.design_samples is not None and self.measures is not None
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the first coordinate in each output column and unit deviation.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The first coordinate in each output column and unit deviation.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean))


class RecordingMapping:
    """Return performance x and feasibility 1 - x, and retain each evaluation batch."""

    def __init__(self) -> None:
        """Initialize an empty list of physically evaluated design batches.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.calls: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        """Record designs and return performance x, feasibility 1 - x, and coordinate metadata.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Record designs and return performance x, feasibility 1 - x, and coordinate metadata.
        """
        samples = np.asarray(designs, dtype=float)
        self.calls.append(samples.copy())
        return MappingResult(samples[:, :1], 1.0 - samples[:, :1], {"designs": samples.tolist()})


def response(designs: FloatArray) -> FloatArray:
    """Evaluate the controlled analytic response y = x for every proposed row.

    Parameters
    ----------
    designs : FloatArray
        Design coordinates with one row per sample and one column per coordinate.

    Returns
    -------
    FloatArray
        ``designs[:, :1]``.
    """
    return designs[:, :1]


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if a collaborator is invoked after a required boundary rejection.

    Parameters
    ----------
    *args : object
        Positional collaborator arguments accepted by the deliberate rejection sentinel.
    **kwargs : object
        Keyword collaborator arguments accepted by the deliberate rejection sentinel.

    Returns
    -------
    Never
        Does not return. Raises AssertionError when invoked.

    Raises
    ------
    AssertionError
        The deliberate failure occurs whenever this callback is invoked.
    """
    raise AssertionError("unexpected collaborator work")


def test_top_down_orchestrates_injected_limit_and_exploration_strategies() -> None:
    """Both injected strategies select controlled boundary and exploration designs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent injected limit and exploration strategies from losing their selection mode
    or measured responses.
    """
    candidates = np.array([[-0.75], [-0.5], [0.5], [0.75]])

    def sampler(design_space: Box, number_candidates: int, rng: np.random.Generator) -> FloatArray:
        """Copy the controlled candidate pool without random sampling.

        Parameters
        ----------
        design_space : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        number_candidates : int
            Requested positive candidate count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        FloatArray
            ``candidates.copy()``.
        """
        return candidates.copy()

    def optimizer(
        acquisition: Callable[[FloatArray], FloatArray],
        design_space: Box,
        starts: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Copy supplied starts without changing their acquisition ranking.

        Parameters
        ----------
        acquisition : Callable[[FloatArray], FloatArray]
            Callback that returns one acquisition score per design row.
        design_space : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        starts : FloatArray
            Finite real coordinate matrix containing one optimizer start per row.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.

        Returns
        -------
        FloatArray
            ``starts.copy()``.
        """
        return starts.copy()

    class RegionalSurrogate(GaussianProcessSurrogate):
        """Use formula-based response regions and increasing controlled uncertainty."""

        def predict(self, designs: FloatArray) -> Prediction:  # type: ignore[override]
            """Keep the boundary at half a unit and prefer outer exploration points.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Keep the boundary at half a unit and prefer outer exploration points.
            """
            return Prediction(designs**2, 0.2 + np.abs(designs))

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Give acquisition queries the same controlled uncertainty.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Give acquisition queries the same controlled uncertainty.
            """
            return self.predict(designs)

        def predict_latent_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Give single-output acquisition queries the same controlled uncertainty.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : MeasureSelection
                Zero-based output selection with the rules of ``select_prediction``.

            Returns
            -------
            Prediction
                The selected columns of :meth:`predict`.
            """
            return select_prediction(self.predict(designs), measure_index)

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Give the mean-only region checks the selected formula-based responses.

            The overridden ``predict`` has no ``measure_index`` keyword, so this subclass
            also overrides ``predict_selected``. The inherited ``predict_mean`` then reads
            the same overridden responses.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : MeasureSelection
                Zero-based output selection with the rules of ``select_prediction``.

            Returns
            -------
            Prediction
                The selected columns of :meth:`predict`.
            """
            return select_prediction(self.predict(designs), measure_index)

    result: TopDownActiveLearningResult = train_top_down(
        lambda: RegionalSurrogate(length_scale=0.4, optimize_hyperparameters=False),
        lambda designs: designs**2,
        np.array([[-1.0], [0.0], [1.0]]),
        Box(np.array([-1.0]), np.array([1.0])),
        upper_limits=np.array([0.25]),
        iterations=2,
        limit_strategy=LimitCandidateStrategy(
            sampler=sampler, optimizer=optimizer, number_candidates=4
        ),
        exploration_strategy=ExplorationCandidateStrategy(
            sampler=sampler, optimizer=optimizer, number_candidates=4
        ),
        pure_exploration_cadence=2,
        allow_repeated_evaluations=True,
        rng=np.random.default_rng(8),
    )
    assert [record.mode for record in result.iterations] == [
        CandidateMode.LIMIT,
        CandidateMode.EXPLORATION,
    ]
    # Every iteration samples the limit |x| = 0.5. The exploration round adds |x| = 0.75.
    for record in result.iterations:
        assert set(record.selected_designs[:, 0]) <= {-0.75, -0.5, 0.5, 0.75}
        assert 0.5 in np.abs(record.selected_designs[:, 0])
        assert_allclose(record.selected_measures, record.selected_designs**2, atol=1e-12)
    assert 0.75 in np.abs(result.iterations[1].selected_designs[:, 0])
    retained = np.vstack(
        (
            np.array([[-1.0], [0.0], [1.0]]),
            *(record.selected_designs for record in result.iterations),
        )
    )
    assert_allclose(result.design_samples, retained, atol=1e-12)
    assert_allclose(result.measures, result.design_samples**2, atol=1e-12)


def test_top_down_matches_individual_limit_and_supplemental_exploration_cadence() -> None:
    """Split limits and exploration cover every requested response region.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent regional cadence from omitting split-limit or supplemental exterior
    requests.
    """
    requests: list[CandidateRequest] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the regional request and return its controlled boundary or exterior design.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request containing the model, bounds, response region, generator, and
            eligibility controls.

        Returns
        -------
        CandidateSelection
            ``CandidateSelection(np.array([[value]]), np.array([1.0]))``, using the controlled
            values described above.
        """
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
        CoordinateSurrogate,
        lambda designs: designs.copy(),
        np.array([[0.4]]),
        UNIT_BOX,
        lower_limits=0.2,
        upper_limits=0.8,
        iterations=2,
        limit_strategy=strategy,
        exploration_strategy=strategy,
        individual_limit_cadence=1,
        pure_exploration_cadence=1,
    )
    assert_allclose(
        np.sort(result.iterations[0].selected_designs[:, 0]),
        [0.1, 0.25, 0.5, 0.75, 0.9],
        atol=1e-12,
    )
    assert_allclose(
        result.iterations[0].selected_measures, result.iterations[0].selected_designs, atol=1e-12
    )
    assert result.iterations[1].selected_designs.shape == (0, 1)
    assert result.iterations[1].skipped_repeated_evaluations == 5
    requested_regions = {
        (request.mode, request.region_lower, request.region_upper) for request in requests
    }
    assert {
        (CandidateMode.LIMIT, None, 0.8),
        (CandidateMode.LIMIT, 0.2, None),
        (CandidateMode.EXPLORATION, 0.2, 0.8),
        (CandidateMode.EXPLORATION, None, 0.8),
        (CandidateMode.EXPLORATION, 0.2, None),
    } <= requested_regions
    # Round 2 finds only known designs; it keeps its record and the run continues.
    assert result.stop_reason == "iterations-completed"


def test_top_down_skips_rounds_without_a_scheduled_request() -> None:
    """With limit sampling off and exploration every third round, only rounds 3 and 6 run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Rounds 1, 2, 4, 5, and 7 request no proposal. They make no record, so the run completes its
    iterations. Round 6 is the last round that requests proposals, so it keeps the final checkpoint.

    Regression: Prevent unscheduled rounds from producing work records or displacing the final
    scheduled checkpoint.
    """
    designs = iter([0.1, 0.3, 0.6, 0.9])

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next novel design for each of the two exploration requests.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request containing the model, bounds, response region, generator, and
            eligibility controls.

        Returns
        -------
        CandidateSelection
            ``CandidateSelection(np.array([[next(designs)]]))``, using the controlled values
            described above.
        """
        return CandidateSelection(np.array([[next(designs)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=7,
        individual_limit_cadence=None,
        pure_exploration_cadence=3,
        exploration_strategy=explore,
        snapshot_policy=ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=10),
    )
    assert [record.iteration for record in result.iterations] == [3, 6]
    assert result.stop_reason == "iterations-completed"
    assert result.completed_rounds == 2
    assert result.evaluated_rows == 5
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == 6


@pytest.mark.parametrize("stop_without_progress", [False, True])
def test_top_down_stops_after_an_empty_requested_round_only_on_request(
    stop_without_progress: bool,
) -> None:
    """An empty requested round ends the run only with ``stop_without_progress=True``.

    Parameters
    ----------
    stop_without_progress : bool
        Stop option of the run under test.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Exploration runs every second round, so rounds 1, 3, and 5 request nothing. Round 2
    evaluates two novel designs, round 4 proposes the same two designs again, and round 6
    proposes two novel designs. The default reaches round 6. The option stops after the
    record of round 4 with ``no-novel-designs``. The unscheduled rounds never stop the run,
    and the final checkpoint stays at the last update, round 2.

    Regression: Prevent the option from ignoring an empty requested round, from stopping at
    an unscheduled round, or from changing the default continuation.
    """
    proposals = {2: [0.1, 0.2], 4: [0.1, 0.2], 6: [0.8, 0.9]}

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next scripted design of the requested round.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request; only its round number selects the design.

        Returns
        -------
        CandidateSelection
            One scripted design of that round.
        """
        return CandidateSelection(np.array([[proposals[request.iteration].pop(0)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=6,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=explore,
        stop_without_progress=stop_without_progress,
    )
    if stop_without_progress:
        assert [record.iteration for record in result.iterations] == [2, 4]
        assert result.stop_reason == "no-novel-designs"
        assert result.evaluated_rows == 3
        assert result.completed_rounds == 1
    else:
        assert [record.iteration for record in result.iterations] == [2, 4, 6]
        assert result.stop_reason == "iterations-completed"
        assert result.evaluated_rows == 5
        assert result.completed_rounds == 2
    assert result.iterations[1].selected_designs.shape == (0, 1)
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == (2 if stop_without_progress else 6)
    assert result.effective_options is not None
    route_options = result.effective_options.route_options
    assert route_options is not None
    assert route_options["stop_without_progress"] is stop_without_progress


@pytest.mark.parametrize("stop_without_progress", [False, True])
@pytest.mark.parametrize("retain_trace", [True, False])
def test_top_down_counts_requested_rounds_also_without_a_trace(
    retain_trace: bool,
    stop_without_progress: bool,
) -> None:
    """Every round that calls a strategy counts, with or without a retained trace.

    Parameters
    ----------
    retain_trace : bool
        Trace option of the run under test.
    stop_without_progress : bool
        Stop option of the run under test.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Exploration runs every second round, so rounds 1, 3, and 5 call no strategy. Each
    exploration round requests the interval and the upper exterior of the limit 0.5,
    so it pops two scripted designs. Rounds 2 and 6 find novel designs, and round 4
    proposes the known designs again. Without the stop, rounds 2, 4, and 6 call the
    strategy and rounds 2 and 6 update the model. With the stop, the run ends after
    round 4, so two rounds requested proposals and one updated the model. A run
    without a trace keeps no records, so only the counters show the requests.

    Regression: Prevent the counter from skipping empty requested rounds, from counting
    the rounds that the cadences skip, or from depending on trace retention.
    """
    proposals = {2: [0.1, 0.2], 4: [0.1, 0.2], 6: [0.8, 0.9]}

    def explore(request: CandidateRequest) -> CandidateSelection:
        """Return the next scripted design of the requested round.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request; only its round number selects the design.

        Returns
        -------
        CandidateSelection
            One scripted design of that round.
        """
        return CandidateSelection(np.array([[proposals[request.iteration].pop(0)]]))

    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=6,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=explore,
        stop_without_progress=stop_without_progress,
        retain_trace=retain_trace,
    )
    assert (result.proposal_rounds, result.completed_rounds) == (
        (2, 1) if stop_without_progress else (3, 2)
    )
    if retain_trace:
        assert result.proposal_rounds == len(result.iterations)
    else:
        assert result.iterations == ()


def test_top_down_trains_on_finite_rows_and_records_a_rejected_design() -> None:
    """A mapping that returns +Inf for one new design trains on the other rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The response is 1 + 2x, except +Inf at the rejected design 0.6. The round evaluates 0.3 and 0.6.
    The linear model update leaves the rejected row out, so the training data hold 0, 1, and 0.3.
    The round record and the ledger keep the rejected design with its raw +Inf response. The fit
    drops that row.

    Regression: Prevent rejected new designs from entering regression fits or disappearing from
    raw records and the ledger.
    """

    def measure(designs: FloatArray) -> FloatArray:
        """Return 1 + 2x, or +Inf for the rejected design 0.6.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            ``np.where(np.isclose(designs[:, :1], 0.6), np.inf, 1.0 + 2.0 * designs[:, :1])``.
        """
        return np.where(np.isclose(designs[:, :1], 0.6), np.inf, 1.0 + 2.0 * designs[:, :1])

    result = train_top_down(
        LinearSurrogate,
        measure,
        np.array([[0.0], [1.0]]),
        UNIT_BOX,
        upper_limits=2.0,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.3], [0.6]]), np.ones(2)),
    )
    record = result.iterations[0]
    assert_allclose(record.selected_designs, [[0.3], [0.6]], atol=1e-12)
    assert_allclose(record.selected_measures, [[1.6], [np.inf]], atol=1e-12)
    assert_allclose(result.design_samples, [[0.0], [1.0], [0.3]], atol=1e-12)
    assert_allclose(result.measures, [[1.0], [3.0], [1.6]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0], [0.3], [0.6]], atol=1e-12)
    assert (result.evaluated_rows, result.completed_rounds) == (4, 1)


def _inverse_nearest_limit_distance(
    measures: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Weight each row by ``1 / (1 + d)``, where ``d`` is its distance to the nearest limit.

    Parameters
    ----------
    measures : FloatArray
        Selected measures of the fit rows, shape ``(n_rows, 1)``.
    lower, upper : FloatArray
        Normalized limit vectors of length 1; a missing limit is signed infinity.

    Returns
    -------
    FloatArray
        One weight per row. ``np.minimum`` propagates NaN, so a rejected row with an
        infinite measure and an infinite limit gets the weight NaN (``inf - inf``).
    """
    with np.errstate(invalid="ignore"):
        distance = np.minimum(np.abs(measures - lower), np.abs(measures - upper))
    return 1.0 / (1.0 + distance[:, 0])


@pytest.mark.parametrize(
    ("upper_limit", "rejected_from", "expected"),
    [
        (
            0.5,
            np.inf,
            {
                "initial_weights": [1 / 1.1, 1 / 1.15, 1 / 1.5],
                # The exact weighted line -11/144 + (35/36) x.
                "initial_predictions": [-11 / 144, 24 / 144, 59 / 144, 94 / 144, 129 / 144],
                "final_weights": [1 / 1.1, 1 / 1.15, 1 / 1.5, 1 / 1.1025],
                "final_predictions": [
                    -0.119356024406381,
                    0.1237286811732705,
                    0.366813386752922,
                    0.6098980923325735,
                    0.852982797912225,
                ],
            },
        ),
        (
            None,
            0.9,
            {
                "initial_weights": [1 / 1.1, 1 / 1.15],
                # The exact line through the two retained rows (0, 0) and (0.5, 0.25).
                "initial_predictions": [0.0, 0.125, 0.25, 0.375, 0.5],
                "final_weights": [1 / 1.1, 1 / 1.15, 1 / 1.1025],
                "final_predictions": [
                    -0.0012102689486552989,
                    0.11870110024449873,
                    0.23861246943765274,
                    0.3585238386308068,
                    0.4784352078239608,
                ],
            },
        ),
    ],
    ids=["line-model-two-limits", "line-model-rejected-design"],
)
def test_training_weight_function_weights_the_initial_fit_and_each_update(
    upper_limit: float | None,
    rejected_from: float,
    expected: dict[str, list[float]],
) -> None:
    """The weight rule sets the weights of the initial fit and of the refit after a round.

    Parameters
    ----------
    upper_limit : float | None
        Upper limit of the case; None leaves the upper side unrestricted (``+inf``).
    rejected_from : float
        Designs at or above this coordinate return ``+inf`` (a rejected design).
    expected : dict[str, list[float]]
        Stored weights and predictions at ``0, 0.25, 0.5, 0.75, 1`` of the model before
        the update and of the final model. The values are the G136 reference vector.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The measure is ``x**2``. A line model cannot follow it, so weights change the fit.
    The initial rows are ``0, 0.5, 1``, the lower limit is 0.1, and the weight is
    ``1 / (1 + d)`` with ``d`` the distance to the nearest limit. With the upper limit
    0.5, the measures ``0, 0.25, 1`` have the distances ``0.1, 0.15, 0.5``. The round
    adds the design 0.45 with the measure 0.2025 at the distance 0.1025, and the refit
    weights all four rows in fit order. In the second case, the design 1 is rejected.
    Its weight is ``inf - inf``, NaN, which the trainer sets to zero, and the fit keeps
    the two other rows. The weighted case-1 line differs from the unweighted line of
    the same four rows by about 0.011 at ``x = 0``.

    Regression: Prevent the weight function from being skipped at the initial fit or an
    update, from receiving the rows in another order than the fit, or a NaN weight of a
    rejected design from breaking the fit.
    """

    def measure(designs: FloatArray) -> FloatArray:
        """Return ``x**2``, or ``+inf`` for a design at or above ``rejected_from``.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample.

        Returns
        -------
        FloatArray
            One selected measure per design.
        """
        return np.where(designs[:, :1] < rejected_from, designs[:, :1] ** 2, np.inf)

    result = train_top_down(
        lambda: PolynomialSurrogate(degree=1),
        measure,
        np.array([[0.0], [0.5], [1.0]]),
        UNIT_BOX,
        lower_limits=0.1,
        upper_limits=upper_limit,
        iterations=1,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.45]])),
        training_weight_function=_inverse_nearest_limit_distance,
    )
    query = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    initial = result.iterations[0].model_before_update
    assert isinstance(initial, PolynomialSurrogate)
    assert isinstance(result.model, PolynomialSurrogate)
    assert initial.sample_weight is not None and result.model.sample_weight is not None
    assert_allclose(initial.sample_weight, expected["initial_weights"], rtol=0, atol=1e-15)
    assert_allclose(
        initial.predict(query).mean[:, 0], expected["initial_predictions"], rtol=1e-12, atol=1e-12
    )
    assert_allclose(result.model.sample_weight, expected["final_weights"], rtol=0, atol=1e-15)
    final = result.model.predict(query).mean[:, 0]
    assert_allclose(final, expected["final_predictions"], rtol=1e-12, atol=1e-12)
    if upper_limit is not None:
        unweighted = PolynomialSurrogate(degree=1).fit(result.design_samples, result.measures)
        assert abs(final[0] - unweighted.predict(query[:1]).mean[0, 0]) > 1e-3


@pytest.mark.parametrize("route", ["factory", "resumed", "mapping"])
def test_training_weight_function_requires_a_weighted_model_before_evaluation(
    route: str,
) -> None:
    """A model whose ``fit`` takes no ``sample_weight`` fails before any evaluation.

    Parameters
    ----------
    route : str
        ``"factory"`` creates a ``GaussianProcessSurrogate``. ``"resumed"`` passes a
        fitted ``CoordinateSurrogate`` as ``initial_model``. ``"mapping"`` runs
        ``train_top_down_mapping`` with the default ``model_type``, whose Gaussian-process
        model takes no weights.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The trainer checks a resumed model at entry and a new model after its creation and
    before the initial evaluation, so the counting measure function or mapping is never
    called.

    Regression: Prevent an unsupported model from spending expensive evaluations before
    it fails.
    """
    calls: list[FloatArray] = []

    def measure(designs: FloatArray) -> FloatArray:
        """Record the designs and return ``y = x``.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample.

        Returns
        -------
        FloatArray
            ``designs[:, :1]``.
        """
        calls.append(designs)
        return designs[:, :1]

    mapping = RecordingMapping()
    resumed = (
        CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
        if route == "resumed"
        else None
    )
    with pytest.raises(TypeError, match="sample_weight"):
        if route == "mapping":
            train_top_down_mapping(
                mapping,
                [0.0],
                [1.0],
                upper_limits=0.5,
                iterations=1,
                training_weight_function=_inverse_nearest_limit_distance,
                rng=0,
            )
        else:
            train_top_down(
                GaussianProcessSurrogate if route == "factory" else forbidden,
                measure,
                np.array([[0.0], [0.5], [1.0]]),
                UNIT_BOX,
                upper_limits=0.5,
                iterations=1,
                initial_model=resumed,
                training_weight_function=_inverse_nearest_limit_distance,
            )
    assert calls == []
    assert mapping.calls == []


def test_training_weight_function_rejects_a_wrong_weight_count() -> None:
    """A weight vector that does not hold one weight per fit row raises ``ValueError``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The initial fit has three rows, and the function returns two weights.

    Regression: Prevent a misaligned weight vector from reaching the model silently.
    """
    with pytest.raises(ValueError, match="one weight per fit row"):
        train_top_down(
            lambda: PolynomialSurrogate(degree=1),
            response,
            np.array([[0.0], [0.5], [1.0]]),
            UNIT_BOX,
            upper_limits=0.5,
            iterations=0,
            training_weight_function=lambda measures, lower, upper: np.ones(2),
        )


def test_top_down_records_skipped_rounds_and_round_stage_times(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The run records its initial fit, a skipped round, and one timed requesting round.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest fixture that captures emitted logging records and restores its logging changes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The run evaluates the one initial design and fits. With limit sampling off and exploration
    every second round, round 1 requests nothing and is skipped with a WARNING record. Round 2
    evaluates the novel design 0.25, so one round completes. A stage time depends on the
    machine, so the pattern ``seconds`` checks only its number form.

    Regression: Prevent lost round progress, lost stage times, or a lost skip warning.
    """
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.top_down")
    train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        UNIT_BOX,
        upper_limits=0.5,
        iterations=2,
        individual_limit_cadence=None,
        pure_exploration_cadence=2,
        exploration_strategy=lambda request: CandidateSelection(np.array([[0.25]])),
    )
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.top_down"]
    seconds = r"[0-9.e+-]+"
    expected = [
        (
            logging.INFO,
            rf"Initial model fitted: new evaluations 1; evaluation {seconds} s, "
            rf"fitting {seconds} s",
        ),
        (logging.WARNING, r"No candidate request scheduled\. Skipping iteration 1\."),
        (logging.INFO, r"Starting iteration 2\.\.\."),
        (
            logging.INFO,
            rf"Done with iteration 2: new evaluations 1; proposal {seconds} s, "
            rf"evaluation {seconds} s, fitting {seconds} s",
        ),
        (logging.INFO, r"Completed 1 rounds; iterations-completed"),
    ]
    assert len(records) == len(expected)
    for record, (level, pattern) in zip(records, expected, strict=True):
        assert record.levelno == level
        assert re.fullmatch(pattern, record.getMessage()), record.getMessage()


def test_top_down_rejects_custom_outside_candidates_before_evaluation() -> None:
    """Invalid extension output cannot reach the costly mapping callback.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent custom exterior candidates from reaching costly physical evaluation.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="candidate strategy"):
        train_top_down(
            LinearSurrogate,
            forbidden,
            np.empty((0, 1)),
            Box([0], [1]),
            upper_limits=0.5,
            initial_model=model,
            iterations=1,
            limit_strategy=lambda _: CandidateSelection(np.array([[2.0]]), np.array([1.0])),
        )


def test_top_down_rejects_nan_cadence() -> None:
    """not a number (NaN) cannot silently disable a selection cadence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Cadence is the interval between the indicated kinds of training rounds.

    Regression: Prevent NaN cadence from silently disabling candidate requests.
    """
    with pytest.raises(ValueError, match="cadence"):
        train_top_down(
            LinearSurrogate,
            lambda x: x,
            np.array([[0.0], [1.0]]),
            Box([0], [1]),
            individual_limit_cadence=np.nan,
        )


def test_top_down_can_skip_repeated_evaluations_and_report_them() -> None:
    """Exact duplicate proposals can be skipped explicitly without evaluator calls.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent known proposals from being evaluated when repeat suppression is requested.
    """
    x = np.array([[0.0], [1.0]])
    result = train_top_down(
        LinearSurrogate,
        forbidden,
        x,
        Box([0], [1]),
        upper_limits=0.5,
        initial_model=LinearSurrogate().fit(x, x),
        iterations=1,
        allow_repeated_evaluations=False,
        limit_strategy=lambda _: CandidateSelection(np.array([[1.0]]), np.array([0.0])),
    )
    assert result.iterations[0].skipped_repeated_evaluations == 1
    assert result.iterations[0].selected_designs.size == 0


def test_custom_strategy_sees_latent_acquisition_uncertainty() -> None:
    """A custom strategy that calls request.model.predict receives latent uncertainty.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The model adds noise variance 0.5**2 - 0.1**2 = 0.24 only to response uncertainty, so latent
    deviation 0.1 identifies the acquisition quantity.

    Regression: Prevent custom strategies from receiving noisy response uncertainty instead of
    latent acquisition uncertainty.
    """

    class LatentAwareModel(CoordinateSurrogate):
        """Predict y = x with latent deviation 0.1 and response deviation 0.5."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the response deviation, which includes observation noise.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The response deviation, which includes observation noise.
            """
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.5), "response")

        def predict_latent(self, designs: FloatArray) -> Prediction:
            """Return the latent deviation, which excludes observation noise.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The latent deviation, which excludes observation noise.
            """
            return Prediction(designs[:, :1], np.full_like(designs[:, :1], 0.1), "latent")

    seen: list[tuple[Prediction, FloatArray | None]] = []

    def strategy(request: CandidateRequest) -> CandidateSelection:
        """Record the strategy view of the model, then propose one novel design.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request containing the model, bounds, response region, generator, and
            eligibility controls.

        Returns
        -------
        CandidateSelection
            ``CandidateSelection(np.array([[0.5]]), np.ones(1))``, using the controlled values
            described above.
        """
        seen.append(
            (request.model.predict(np.array([[0.25], [0.75]])), request.model.design_samples)
        )
        return CandidateSelection(np.array([[0.5]]), np.ones(1))

    train_top_down(
        LatentAwareModel,
        response,
        np.array([[0.0]]),
        Box([0], [1]),
        upper_limits=1,
        iterations=1,
        individual_limit_cadence=np.inf,
        limit_strategy=strategy,
    )
    prediction, designs = seen[0]
    assert prediction.uncertainty_kind == "latent"
    assert_allclose(prediction.standard_deviation, [[0.1], [0.1]], atol=1e-12)
    assert_allclose(prediction.mean, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(designs, [[0.0]], atol=1e-12)


@pytest.mark.parametrize("strategy_type", [LimitCandidateStrategy, ExplorationCandidateStrategy])
@pytest.mark.parametrize("refine_to_known", [False, True])
def test_builtin_strategy_ranks_novel_rows_before_truncation(
    strategy_type: type[LimitCandidateStrategy] | type[ExplorationCandidateStrategy],
    refine_to_known: bool,
) -> None:
    """Known winners and known refinements cannot hide an available novel design.

    Parameters
    ----------
    strategy_type : type[LimitCandidateStrategy] | type[ExplorationCandidateStrategy]
        Case value: ``LimitCandidateStrategy``, ``ExplorationCandidateStrategy``.
    refine_to_known : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent known pool winners or refinements from hiding a lower-ranked novel
    candidate.
    """
    strategy = strategy_type(
        number_candidates=2,
        sampler=lambda *_: np.array([[0.5], [0.25]]),
        optimizer=(lambda *_: np.array([[0.5]])) if refine_to_known else None,
    )
    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
        exploration_strategy=strategy,
        pure_exploration_cadence=1 if strategy_type is ExplorationCandidateStrategy else None,
    )
    assert_allclose(result.design_samples, [[0.5], [0.25]], atol=1e-12)
    assert result.evaluated_rows == 2


def test_candidate_pool_duplicates_do_not_hide_another_novel_row() -> None:
    """A two-design selection contains two distinct novel coordinates before evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent duplicate pool entries from consuming slots intended for distinct novel
    designs.
    """
    strategy = LimitCandidateStrategy(
        number_candidates=3,
        number_selected=2,
        sampler=lambda *_: np.array([[0.25], [0.25], [0.75]]),
    )
    result = train_top_down(
        CoordinateSurrogate,
        response,
        np.array([[0.5]]),
        Box([0], [1]),
        upper_limits=0.5,
        iterations=1,
        limit_strategy=strategy,
    )
    assert_allclose(np.sort(result.design_samples[:, 0]), [0.25, 0.5, 0.75], atol=1e-12)


def test_standalone_candidate_request_keeps_repeat_selection_default() -> None:
    """A standalone request permits repeats, so the known best limit candidate remains.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent standalone candidate requests from unexpectedly suppressing repeated
    selections.
    """
    request = CandidateRequest(
        CoordinateSurrogate().fit(np.array([[0.5]]), np.array([[0.5]])),
        Box([0], [1]),
        np.array([-np.inf]),
        np.array([0.5]),
        1,
        CandidateMode.LIMIT,
        np.random.default_rng(1),
        evaluation_ledger=np.array([[0.5]]),
    )
    selection = LimitCandidateStrategy(
        number_candidates=2, sampler=lambda *_: np.array([[0.5], [0.25]])
    )(request)
    assert_allclose(selection.designs, [[0.5]], atol=1e-12)


def test_limit_strategy_selected_output_preserves_named_latent_uncertainty() -> None:
    """A latent-uncertainty margin ranks x = 0.25 above x = 0.75 for the limit 0.5.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With factor 1, the deviations 1 - x give the margins 0.75 - 0.25 = 0.5 and 0.25 - 0.25 = 0. The
    acquisition requires the latent uncertainty name.

    Regression: Prevent selected-output acquisition from losing its named latent deviation and
    reversing rankings.
    """

    class DecreasingUncertainty(CoordinateSurrogate):
        """Return the first coordinate as mean and one minus it as latent deviation."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return mean x and latent deviation 1 - x.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                Mean x and latent deviation 1 - x.
            """
            return Prediction(designs[:, :1], 1.0 - designs[:, :1], "latent")

    strategy = LimitCandidateStrategy(
        number_candidates=2,
        sampler=lambda box, count, rng: np.array([[0.25], [0.75]]),
        acquisition_function=lambda prediction, lower, upper, factor: gaussian_straddle_acquisition(
            prediction, lower, upper, 1.0, uncertainty_kind="latent"
        ),
    )
    model = DecreasingUncertainty().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]]))
    result = strategy(
        CandidateRequest(
            model,
            UNIT_BOX,
            np.array([-np.inf]),
            np.array([0.5]),
            1,
            CandidateMode.LIMIT,
            np.random.default_rng(1),
            measure_index=0,
        )
    )
    assert_allclose(result.designs, [[0.25]], atol=1e-12)


def test_direct_candidate_strategies_request_latent_gp_acquisition_quantity() -> None:
    """Exploration scores equal the latent Gaussian process (GP) deviations of the candidates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent direct candidate strategies from using response rather than latent
    Gaussian-process uncertainty.
    """
    model = GaussianProcessSurrogate(
        kernel_candidates=None,
        basis_candidates=None,
        noise_standard_deviation=0.5,
        optimize_hyperparameters=False,
        standardize=False,
    ).fit([[0.0], [1.0]], [0.0, 2.0])
    starts = np.array([[0.3], [0.7]])
    request = CandidateRequest(
        model,
        UNIT_BOX,
        np.array([-np.inf]),
        np.array([1.0]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(1),
    )
    exploration = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: starts, number_candidates=2, save_candidates=True
    )
    selection = exploration(request)
    assert_allclose(
        selection.candidate_acquisition,
        model.predict(starts, uncertainty_kind="latent").standard_deviation[:, 0],
        atol=1e-12,
    )
    limit = LimitCandidateStrategy(
        sampler=lambda box, count, rng: starts,
        number_candidates=2,
        acquisition_function=lambda prediction, lower, upper, factor: gaussian_straddle_acquisition(
            prediction, lower, upper, factor, uncertainty_kind="latent"
        ),
    )
    assert np.all(request.design_space.classify(limit(request).designs)[0])


def test_point_exploration_selects_the_requested_response_region() -> None:
    """Distance-based exploration selects 0.1 inside [0, 0.4], rather than 0.9.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent point-model exploration from choosing candidates outside an available
    requested region.
    """
    model = LinearSurrogate().fit(np.array([[0.0], [0.2]]), np.array([[0.0], [0.2]]))
    request = CandidateRequest(
        model,
        UNIT_BOX,
        np.array([0.0]),
        np.array([0.4]),
        1,
        CandidateMode.EXPLORATION,
        np.random.default_rng(0),
        0,
        0.0,
        0.4,
    )
    strategy = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: np.array([[0.1], [0.9]]), number_candidates=2
    )
    assert_allclose(strategy(request).designs, [[0.1]], atol=1e-12)


def test_point_model_exploration_selects_analytic_maximin_design_from_large_pools() -> None:
    """Point-model exploration selects the analytic maximum nearest-observation distance.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All retained observations lie at the origin in a unit box. Candidate distance therefore equals
    its first coordinate and reaches one at [1, 0].

    Regression: Prevent large-pool point exploration from losing the analytic maximum
    nearest-observation distance.
    """

    class PointSurrogate(CoordinateSurrogate):
        """Reuse coordinate means without uncertainty to test rejection of uncertainty-only
        strategies.
        """

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the coordinate prediction without a standard-deviation capability.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The coordinate prediction without a standard-deviation capability.
            """
            return Prediction(super().predict(designs).mean, None)

    candidate_count = 1_100
    candidates = np.column_stack(
        (np.linspace(0.0, 1.0, candidate_count), np.zeros(candidate_count))
    )
    training = np.zeros((1_200, 2))
    strategy = ExplorationCandidateStrategy(
        sampler=lambda box, count, rng: candidates.copy(), number_candidates=candidate_count
    )
    selection = strategy(
        CandidateRequest(
            PointSurrogate().fit(training, training[:, :1]),
            Box(np.zeros(2), np.ones(2)),
            np.array([-np.inf]),
            np.array([np.inf]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
        )
    )
    assert_allclose(selection.designs, [[1.0, 0.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(selection.acquisition, [1.0])


@pytest.mark.parametrize("refined", [0.25, 0.9])
def test_exploration_prefers_regional_members_across_sampled_and_refined_pools(
    refined: float,
) -> None:
    """A separate optimizer batch cannot trigger fallback when a novel regional member exists.

    Parameters
    ----------
    refined : float
        Case value: ``0.25``, ``0.9``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent refined exterior pools from triggering fallback while the sampled pool has a
    novel regional member.
    """

    class IncreasingUncertainty(CoordinateSurrogate):
        """Give larger coordinates greater uncertainty while keeping mean y = x."""

        def predict(self, designs: FloatArray) -> Prediction:
            """Return the analytic response and deviation x.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                The analytic response and deviation x.
            """
            return Prediction(designs[:, :1], designs[:, :1])

    candidates = np.array([[0.25], [0.75]]) if refined > 0.5 else np.array([[0.6], [0.75]])
    selection = ExplorationCandidateStrategy(
        number_candidates=2,
        sampler=lambda *_: candidates,
        optimizer=lambda *_: np.array([[refined]]),
    )(
        CandidateRequest(
            IncreasingUncertainty().fit(np.array([[0.5]]), np.array([[0.5]])),
            Box([0], [1]),
            np.array([0.0]),
            np.array([0.5]),
            1,
            CandidateMode.EXPLORATION,
            np.random.default_rng(1),
            measure_index=0,
            region_lower=0.0,
            region_upper=0.5,
            evaluation_ledger=np.array([[0.5]]),
            allow_repeated_evaluations=False,
        )
    )
    assert_allclose(selection.designs, [[0.25]], atol=1e-12)
    assert np.all(selection.is_in_requested_region)
    assert not selection.used_region_fallback


@pytest.mark.parametrize("count", [1, 3])
def test_top_down_initializer_requires_requested_rows(count: int) -> None:
    """Too few and too many initial rows fail before expensive evaluation.

    Parameters
    ----------
    count : int
        Case value: ``1``, ``3``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent incorrect initial sample counts from reaching physical evaluation.
    """
    with pytest.raises(ValueError, match="sampling"):
        train_top_down_mapping(
            forbidden,
            [0.0],
            [1.0],
            iterations=0,
            number_initial_evaluations=2,
            initial_sampling_function=lambda box, requested, rng: np.zeros((count, 1)),
        )


@pytest.mark.parametrize(
    ("model_type", "error"),
    [
        ("point", ValueError),
        ("pointprediction", ValueError),
        ("point prediction", ValueError),
        (1, TypeError),
    ],
)
def test_top_down_mapping_rejects_model_type_near_misses(
    model_type: str | int,
    error: type[Exception],
) -> None:
    """A model type that names neither ``"gaussian"`` nor ``"point-prediction"`` fails before work.

    Parameters
    ----------
    model_type : str | int
        Case value: a short form, a form without the hyphen, a form with a space, or an
        integer.
    error : type[Exception]
        Expected exception: ``ValueError`` for a string, ``TypeError`` for another type.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The name check runs after the control checks and before the initial sampling, so a
    wrong name calls neither the initial sampler nor the mapping. The choice-name rule folds
    ASCII letter case and reads ``_`` as ``-``, which DesignOptRs applies too; it removes and
    trims nothing, so these near misses name no model type.

    Regression: Prevent an alias from being accepted, so that a name that DesignOptRs rejects
    runs in DesignOptPy.
    """
    mapping = RecordingMapping()
    with pytest.raises(error, match="model_type"):
        train_top_down_mapping(
            mapping,
            [0.0],
            [1.0],
            upper_limits=0.5,
            model_type=model_type,  # type: ignore[arg-type]
            iterations=1,
            initial_sampling_function=forbidden,
        )
    assert mapping.calls == []


@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_top_down_iterations_are_rejected_before_initial_sampling(
    value: bool | float | int,
) -> None:
    """The mapping facade rejects an invalid iteration count before sampling or evaluation.

    Parameters
    ----------
    value : bool | float | int
        Case value: ``True``, ``1.5``, ``-1``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each value checks one rule: a Boolean is not a count, a count must be an integer, and a count
    cannot be negative.

    Regression: Prevent invalid mapping-workflow iteration counts from reaching sampling or
    evaluation.
    """
    with pytest.raises(ValueError, match="iterations"):
        train_top_down_mapping(
            forbidden,
            np.array([0]),
            np.array([1]),
            iterations=value,  # type: ignore[arg-type]
            initial_sampling_function=forbidden,
        )


def test_point_mapping_retains_default_count_and_paired_initial_evidence() -> None:
    """Effective controls expose the default pool and only actually evaluated rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One design variable gives min(1_000_000, floor(53_687_091 / 11)) = 1_000_000.

    Regression: Prevent point workflows from changing the default pool count or retaining
    unevaluated initialization rows.
    """
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=3,
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array([[0.25], [0.25], [0.75]]),
    )
    assert result.effective_options.candidate_count == 1_000_000
    assert_allclose(result.initial_designs, [[0.25], [0.75]], atol=1e-12)
    assert_allclose(result.initial_performance, [[0.25], [0.75]], atol=1e-12)


def test_point_mapping_route_option_overrides_the_point_candidate_count() -> None:
    """A sampler setting in the route options takes precedence over point_candidate_count.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent common point-candidate counts from overriding explicit route sampler counts.
    """
    result = train_top_down_mapping(
        lambda x: x,
        [0.0],
        [1.0],
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=2,
        iterations=0,
        point_candidate_count=5,
        sampling_limits_options={"acquisition_parameters": {"NumberOfCandidates": 7}},
    )
    assert result.effective_options.candidate_count == 7


@pytest.mark.parametrize(
    "mapping,designs,performance,feasibility_columns",
    [
        pytest.param(
            lambda designs: (designs[:, :1], []),
            [[0.25], [0.75]],
            [[0.25], [0.75]],
            0,
            id="empty-output-group",
        ),
        pytest.param(
            lambda designs: (np.array([designs[0, 0], 1.0 - designs[0, 0]]), None),
            [[0.25]],
            [[0.25, 0.75]],
            None,
            id="vector-for-one-design",
        ),
    ],
)
def test_top_down_mapping_reads_output_groups_by_design_row(
    mapping: Callable[[FloatArray], tuple[FloatArray, list[float] | None]],
    designs: list[list[float]],
    performance: list[list[float]],
    feasibility_columns: int | None,
) -> None:
    """An empty group has zero columns, and a vector for one design is one row.

    Parameters
    ----------
    mapping : Callable[[FloatArray], tuple[FloatArray, list[float] | None]]
        Physical response callback accepting a sample-major design matrix. The pytest parameter
        table defines the paired case values.
    designs : list[list[float]]
        Case value: ``[[0.25], [0.75]]``, ``[[0.25]]``.
    performance : list[list[float]]
        Case value: ``[[0.25], [0.75]]``, ``[[0.25, 0.75]]``.
    feasibility_columns : int | None
        Case value: ``0``, ``None``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent mapping vectors and empty groups from losing sample-major output
    interpretation.
    """
    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=len(designs),
        iterations=0,
        initial_sampling_function=lambda box, count, rng: np.array(designs),
        rng=np.random.default_rng(0),
    )
    assert result.initial_performance is not None
    assert_allclose(result.initial_performance, performance, atol=1e-12)
    if feasibility_columns is not None:
        assert result.initial_physical_feasibility is not None
        assert result.initial_physical_feasibility.shape == (len(designs), feasibility_columns)


def test_top_down_mapping_facade_initializes_forwards_options_and_traces_mapping() -> None:
    """The mapping workflow initializes observations and forwards callback options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent mapping initialization from losing selected measures, option precedence, or
    trace metadata.
    """
    mapping = RecordingMapping()
    model_options_seen: list[Mapping[str, object]] = []
    sampler_options_seen: list[Mapping[str, object]] = []
    initial_requests: list[tuple[int, int, FloatArray]] = []
    limit_requests: list[tuple[int, object, object]] = []

    def model_factory(**options: int) -> CoordinateSurrogate:
        """Record constructor options and return an unfitted first-coordinate surrogate.

        Parameters
        ----------
        **options : int
            Keyword settings forwarded to the controlled model or optimizer; defaults are described
            above.

        Returns
        -------
        CoordinateSurrogate
            First-coordinate predictor with the retained observations.
        """
        model_options_seen.append(options)
        return CoordinateSurrogate()

    def initial_sampler(
        box: Box, count: int, rng: np.random.Generator, *, marker: int
    ) -> FloatArray:
        """Record the marker, count, and bounds, then return repeated designs at x = 0.4.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        marker : int
            Integer marker recorded with the initialization sample request.

        Returns
        -------
        FloatArray
            ``np.full((count, 1), 0.4)``.
        """
        initial_requests.append((marker, count, box.as_array()))
        return np.full((count, 1), 0.4)

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
        common_token: int,
        limit_token: int,
    ) -> FloatArray:
        """Record the requested limits and option tokens, then propose the midpoint x = 0.5.

        Parameters
        ----------
        model : CoordinateSurrogate
            Controlled fitted or unfitted model required by the behavior described above.
        design_space : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        measure_index : int
            Zero-based output index, ordered index vector, or Boolean output mask; the test states
            supported forms.
        lower_limit : float | None
            Optional lower response limit of the requested region.
        upper_limit : float | None
            Optional upper response limit of the requested region.
        rng : np.random.Generator | None
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        evaluation_ledger : FloatArray | None
            Optional matrix of previously evaluated design coordinates.
        allow_repeated_evaluations : bool
            Whether known design coordinates remain eligible for new evaluations.
        common_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.
        limit_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``np.array([[0.5]])``.
        """
        limit_requests.append((measure_index, lower_limit, upper_limit))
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
        point_candidate_count=5,
        initial_sampling_function=initial_sampler,
        initial_sampling_options={"marker": 3},
        sampling_limits_function=limit_sampler,
        sampling_common_options={"common_token": 7},
        sampling_limits_options={"limit_token": 11},
        rng=np.random.default_rng(6),
    )
    for marker, count, box in initial_requests:
        assert (marker, count) == (3, 4)
        assert_allclose(box, [[0.4], [0.4]], rtol=1e-12, atol=1e-12)
    assert initial_requests
    assert limit_requests
    # The point count binds only to the random samplers, so the custom sampler gets none.
    assert all(request == (0, 0.2, 0.8) for request in limit_requests)
    assert {"constructor_token": 9} in model_options_seen
    assert {"common_token": 7, "limit_token": 11} in sampler_options_seen
    assert_allclose(result.initial_designs, [[0.4]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.initial_performance, [[0.4]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.initial_physical_feasibility, [[0.6]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.measures, [[0.6], [0.5]])
    assert result.measure_choice == "physical-feasibility"
    assert result.model_type == "point-prediction"
    assert result.iterations[0].response_metadata == {"designs": [[0.5]]}
    assert_allclose(result.iterations[0].performance, [[0.5]], rtol=1e-12, atol=1e-12)


def test_point_prediction_route_with_its_default_model_fits_the_limit_contour() -> None:
    """The response x**2 + y**2 equals the upper limit 0.5 on the circle of radius sqrt(0.5).

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The route uses its default model, a cascade-forward network with 10 hidden units, and its
    default 10 initial designs and 30 rounds. The test pins 1000 candidates per route, the pool
    with which the tolerance was calibrated, so it stays fast. The default pool of one million
    candidates resolves the boundary more finely but costs more. With these settings, the contour
    error of seeds 0 to 5 stays below 0.04 at both the minimum and the locked dependency versions. A
    smaller network or fewer rounds missed the tolerance for some seeds at the minimum versions. The
    tolerance is 10% of the limit band width.

    Regression: Prevent the default point model from failing to resolve the learned quadratic
    limit contour.
    """

    def circle_response(designs: FloatArray) -> FloatArray:
        """Return x**2 + y**2 as one response per two-dimensional design row.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            ``(designs[:, 0] ** 2 + designs[:, 1] ** 2)[:, None]``, using the controlled values
            described above.
        """
        return (designs[:, 0] ** 2 + designs[:, 1] ** 2)[:, None]

    result = train_top_down_mapping(
        circle_response,
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        0.0,
        0.5,
        model_type="point-prediction",
        point_candidate_count=1000,
        rng=np.random.default_rng(0),
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    circle = np.sqrt(0.5) * np.column_stack((np.cos(angles), np.sin(angles)))
    assert result.stop_reason == "iterations-completed"
    assert_allclose(result.model.predict(circle).mean, 0.5, atol=0.05)


def test_top_down_mapping_resumes_an_initial_model_without_evaluation() -> None:
    """A fitted initial model bypasses initial sampling and evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent resumed mapping workflows from repeating initialization measurements.
    """
    mapping = RecordingMapping()
    resumed = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.2,
        0.8,
        model_type="point-prediction",
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
        iterations=0,
    )
    assert_allclose(resumed.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(resumed.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(resumed.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12)
    assert mapping.calls == []
    assert resumed.initial_designs.shape == (0, 1)


@pytest.mark.parametrize("keyword", ["rng", "evaluation_ledger"])
def test_top_down_mapping_rejects_sampling_options_that_repeat_workflow_keywords(
    keyword: str,
) -> None:
    """A sampling option cannot silently replace a value that the workflow passes.

    Parameters
    ----------
    keyword : str
        Case value: ``'rng'``, ``'evaluation_ledger'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent callback option mappings from replacing workflow-owned keywords silently.
    """
    with pytest.raises(TypeError, match=keyword):
        train_top_down_mapping(
            RecordingMapping(),
            np.array([0.0]),
            np.array([1.0]),
            0.0,
            1.0,
            model_type="point-prediction",
            model_factory=CoordinateSurrogate,
            new_model_initial_region=np.array([[0.4], [0.4]]),
            new_model_initial_region_growth=0,
            number_initial_evaluations=1,
            iterations=1,
            sampling_common_options={keyword: None},
        )


def test_top_down_mapping_records_an_empty_sampling_round() -> None:
    """A sampler that proposes no designs leaves only the initial evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an empty regional sampling round from adding physical evaluations or
    observations.
    """
    mapping = RecordingMapping()
    empty = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        1.0,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        new_model_initial_region=np.array([[0.4], [0.4]]),
        new_model_initial_region_growth=0,
        number_initial_evaluations=1,
        iterations=1,
        sampling_limits_function=lambda *args, **kwargs: np.empty((0, 1)),
    )
    assert_allclose(np.concatenate(mapping.calls), [[0.4]], atol=1e-12)
    assert_allclose(empty.design_samples, [[0.4]], atol=1e-12)
    assert_allclose(empty.measures, [[0.4]], atol=1e-12)
    assert empty.iterations[0].selected_designs.shape == (0, 1)


def test_top_down_mapping_deduplicates_all_sampling_batches() -> None:
    """Repeated regional proposals retain one evaluation per distinct design.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent overlapping regional batches from evaluating duplicate designs or
    misaligning mapping measures.
    """
    mapping = RecordingMapping()

    def limit_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        """Return overlapping upper- or lower-limit proposals, including repeated x = 0.75 rows.

        Parameters
        ----------
        model : CoordinateSurrogate
            Controlled fitted or unfitted model required by the behavior described above.
        design_space : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        measure_index : int
            Zero-based output index, ordered index vector, or Boolean output mask; the test states
            supported forms.
        lower_limit : float | None
            Optional lower response limit of the requested region.
        upper_limit : float | None
            Optional upper response limit of the requested region.
        rng : np.random.Generator | None
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        evaluation_ledger : FloatArray | None
            Optional matrix of previously evaluated design coordinates.
        allow_repeated_evaluations : bool
            Whether known design coordinates remain eligible for new evaluations.

        Returns
        -------
        FloatArray
            ``np.array([[0.25], [0.5]])``.
        """
        if lower_limit is None:
            return np.array([[0.75], [0.5], [0.75]])
        return np.array([[0.25], [0.5]])

    def exploration_sampler(
        model: CoordinateSurrogate,
        design_space: Box,
        measure_index: int,
        lower_limit: float | None,
        upper_limit: float | None,
        *,
        rng: np.random.Generator | None,
        evaluation_ledger: FloatArray | None,
        allow_repeated_evaluations: bool,
    ) -> FloatArray:
        """Return overlapping interval or exterior proposals to expose cross-batch duplication.

        Parameters
        ----------
        model : CoordinateSurrogate
            Controlled fitted or unfitted model required by the behavior described above.
        design_space : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        measure_index : int
            Zero-based output index, ordered index vector, or Boolean output mask; the test states
            supported forms.
        lower_limit : float | None
            Optional lower response limit of the requested region.
        upper_limit : float | None
            Optional upper response limit of the requested region.
        rng : np.random.Generator | None
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        evaluation_ledger : FloatArray | None
            Optional matrix of previously evaluated design coordinates.
        allow_repeated_evaluations : bool
            Whether known design coordinates remain eligible for new evaluations.

        Returns
        -------
        FloatArray
            ``np.array([[0.5], [0.6]])``.
        """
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
        model_factory=CoordinateSurrogate,
        new_model_initial_region=np.array([[0.4], [0.4]]),
        new_model_initial_region_growth=0,
        number_initial_evaluations=1,
        iterations=1,
        individual_limit_cadence=1,
        pure_exploration_cadence=1,
        sampling_limits_function=limit_sampler,
        sampling_exploration_function=exploration_sampler,
    )
    record = result.iterations[0]
    assert_allclose(
        np.sort(record.selected_designs[:, 0]), [0.1, 0.25, 0.5, 0.6, 0.75, 0.9], atol=1e-12
    )
    assert_allclose(
        np.sort(np.concatenate(mapping.calls)[:, 0]),
        [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9],
        atol=1e-12,
    )
    assert_allclose(record.selected_measures, record.selected_designs, atol=1e-12)
    assert_allclose(record.performance, record.selected_designs, atol=1e-12)
    assert_allclose(record.physical_feasibility, 1.0 - record.selected_designs, atol=1e-12)


def test_top_down_mapping_records_regional_fallback_without_acquisition() -> None:
    """An unreachable exploration region records its fallback and no acquisition value.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The coordinate model predicts y = x. The training designs 0.2 and 0.6, grown by 0.1 of the unit
    width, bound the candidate pool to [0.1, 0.7]. The interval [0, 1] holds every candidate. No
    candidate predicts y > 1 or y < 0, so both exterior requests fall back to the candidate nearest
    their region. The random sampler ranks by distance and computes no acquisition value, so the
    round stores not a number (NaN) for every evaluated design.

    Regression: Prevent regional fallback from inventing acquisition values or misreporting
    membership evidence.
    """
    result = train_top_down_mapping(
        RecordingMapping(),
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        1.0,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=2,
        iterations=1,
        individual_limit_cadence=None,
        pure_exploration_cadence=1,
        point_candidate_count=20,
        initial_sampling_function=lambda box, count, rng: np.array([[0.2], [0.6]]),
        rng=np.random.default_rng(0),
    )
    record = result.iterations[0]
    interval, above, below = record.candidate_selections
    assert interval.used_region_fallback is False
    assert_array_equal(interval.is_in_requested_region, [True])
    for exterior in (above, below):
        assert exterior.used_region_fallback is True
        assert_array_equal(exterior.is_in_requested_region, [False])
        assert exterior.acquisition is None
    assert record.acquisition.shape == (3,)
    assert np.all(np.isnan(record.acquisition))


def test_top_down_mapping_passes_the_ledger_to_a_wrapped_maintained_sampler() -> None:
    """A partial-wrapped random limit sampler still removes the known design 0.4.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The pool holds the known design 0.4 and the novel design 0.6. For the limits [0, 0.45], their
    boundary distances divided by the span 0.45 are 0.11 and 0.33. Neither meets the maximum cutoff
    0.1, so the sampler keeps the candidate nearest the boundary. Without the evaluation ledger that
    is the known design, and the round would evaluate nothing. With the ledger the sampler removes
    0.4 first and selects 0.6.

    Regression: Prevent wrapped maintained samplers from losing the evaluation ledger and
    reselecting known designs.
    """
    mapping = RecordingMapping()
    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        0.0,
        0.45,
        model_type="point-prediction",
        model_factory=CoordinateSurrogate,
        number_initial_evaluations=1,
        iterations=2,
        individual_limit_cadence=np.inf,
        initial_sampling_function=lambda box, count, rng: np.array([[0.4]]),
        sampling_limits_function=functools.partial(
            sample_limit_random,
            acquisition_parameters=2,
            sampling_function=lambda box, count, rng: np.array([[0.4], [0.6]]),
            region_growth_rate=1.0,
        ),
    )
    assert_allclose(result.iterations[0].selected_designs, [[0.6]], atol=1e-12)
    assert_allclose(np.concatenate(mapping.calls), [[0.4], [0.6]], atol=1e-12)
