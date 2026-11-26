# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Bayesian uncertainty learning and basic acquisition-ranked active learning.

Bayesian learning selects, for each output, the design with the largest predicted
uncertainty. Basic learning ranks sampled candidates by an acquisition score.
Controlled models, samplers, and optimizers give analytic selections.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    BayesianUncertaintyOptions,
    GaussianProcessSurrogate,
    LinearSurrogate,
    Prediction,
    SnapshotMode,
    scipy_uncertainty_optimizer,
    train_active,
    train_bayesian_uncertainty,
)

UNIT_BOX = Box(np.array([0.0]), np.array([1.0]))


class CoordinateSurrogate:
    """Retain observations and predict y = x in every output.

    The deviation function receives the designs and the output count. Without it,
    every deviation is one.
    """

    def __init__(
        self, deviation_function: Callable[[FloatArray, int], FloatArray] | None = None
    ) -> None:
        """Initialize empty retained designs and measures without numerical fitting.

        Parameters
        ----------
        deviation_function : Callable[[FloatArray, int], FloatArray] | None, default=None
            Optional callback returning deviations for designs and the requested output count; None
            selects unit deviation.

        Returns
        -------
        None
            No return value.
        """
        self.deviation_function = deviation_function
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
        """Return the first coordinate in each output and the controlled deviation.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The first coordinate in each output and the controlled deviation.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(np.asarray(designs, dtype=float)[:, :1], (1, columns))
        if self.deviation_function is None:
            return Prediction(mean, np.ones_like(mean))
        return Prediction(mean, self.deviation_function(designs, columns))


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


def endpoint_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return equally spaced designs that include both box endpoints.

    Parameters
    ----------
    box : Box
        Finite closed design bounds with matching lower and upper coordinate widths.
    count : int
        Requested number of rows; positive unless the case explicitly checks an empty or invalid
        count.
    rng : np.random.Generator
        Caller-owned NumPy random generator; deterministic fixtures leave it unused.

    Returns
    -------
    FloatArray
        ``np.linspace(box.lower[0], box.upper[0], count)[:, None]``, using the controlled values
        described above.
    """
    return np.linspace(box.lower[0], box.upper[0], count)[:, None]


def keep_starts(
    acquisition: Callable[[FloatArray], FloatArray],
    box: Box,
    starts: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the sampled starts so that ranking alone selects the designs.

    Parameters
    ----------
    acquisition : Callable[[FloatArray], FloatArray]
        Callback that returns one acquisition score per design row.
    box : Box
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


def forbidden(*args: object, **kwargs: object) -> Never:
    """Fail if physical evaluation runs after a required boundary rejection.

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
    raise AssertionError("unexpected physical evaluation")


def test_bayesian_uncertainty_selects_one_optimized_design_per_output() -> None:
    """Deviations x + 1 and 2 - x select x = 1 for output one and x = 0 for output two.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent per-output uncertainty maxima from collapsing into one shared Bayesian
    selection.
    """
    calls: list[FloatArray] = []

    def mapping(designs: FloatArray) -> MappingResult:
        """Record physical inputs and return outputs x and 1 - x plus feasibility 1 - x.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Record physical inputs and return outputs x and 1 - x plus feasibility 1 - x.
        """
        calls.append(designs.copy())
        performance = np.column_stack((designs[:, 0], 1.0 - designs[:, 0]))
        return MappingResult(performance, 1.0 - designs[:, :1], {})

    def deviation(samples: FloatArray, columns: int) -> FloatArray:
        """Return deviations x + 1 and 2 - x for the two controlled outputs.

        Parameters
        ----------
        samples : FloatArray
            Finite real sample coordinates, with one row per design.
        columns : int
            Requested number of response columns; the controlled two-output fixture always returns
            two.

        Returns
        -------
        FloatArray
            ``np.column_stack((samples[:, 0] + 1.0, 2.0 - samples[:, 0]))``, using the controlled
            values described above.
        """
        return np.column_stack((samples[:, 0] + 1.0, 2.0 - samples[:, 0]))

    result = train_bayesian_uncertainty(
        mapping,
        UNIT_BOX,
        iterations=1,
        number_initial_evaluations=2,
        model_factory=lambda: CoordinateSurrogate(deviation),
        allow_repeated_evaluations=True,
        batch_size=3,
        initial_sampling_function=endpoint_sampler,
        sampling_function=endpoint_sampler,
        optimizer=keep_starts,
        rng=np.random.default_rng(2),
    )
    assert len(result.iterations) == 1
    assert len(result.iterations[0].selections) == 2
    # The default policy (cadence 1) keeps the pre-update model of every round.
    assert result.iterations[0].model_before_update is not None
    assert result.iterations[0].model_parameters_before_update is None
    assert result.options.snapshot_policy.mode is SnapshotMode.FULL_MODELS
    assert_allclose(result.iterations[0].evaluated_designs, [[1.0], [0.0]], rtol=1e-12, atol=1e-12)
    assert result.design_samples.shape == (4, 1)
    assert_allclose(
        np.sort(np.concatenate(calls)[:, 0]), [0.0, 0.0, 1.0, 1.0], rtol=1e-12, atol=1e-12
    )
    assert_allclose(result.measures, [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], atol=1e-12)


def test_bayesian_options_reject_a_zero_batch_size() -> None:
    """A batch must contain at least one candidate start.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a zero Bayesian trial batch from entering candidate selection.
    """
    with pytest.raises(ValueError, match="batch_size"):
        BayesianUncertaintyOptions(batch_size=0)


@pytest.mark.parametrize("allow_repeats, expected", [(False, 0.75), (True, 0.25)])
def test_bayesian_ranks_eligible_candidates_before_selecting(
    allow_repeats: bool, expected: float
) -> None:
    """A known maximum does not exclude the next eligible new optimized design.

    Parameters
    ----------
    allow_repeats : bool
        Case value: ``False``, ``True``.
    expected : float
        Case value: ``0.75``, ``0.25``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The deviation 1 - x ranks 0.25 above 0.75, and 0.25 is already observed.

    Regression: Prevent known high-scoring candidates from hiding eligible novel Bayesian
    designs.
    """
    model = CoordinateSurrogate(lambda designs, columns: 1.0 - designs[:, :1]).fit(
        np.array([[0.25]]), np.array([[0.25]])
    )
    result = train_bayesian_uncertainty(
        lambda x: x,
        UNIT_BOX,
        initial_model=model,
        iterations=1,
        batch_size=2,
        sampling_function=lambda box, count, rng: np.resize(np.array([[0.25], [0.75]]), (count, 1)),
        optimizer=keep_starts,
        allow_repeated_evaluations=allow_repeats,
    )
    assert_allclose(result.iterations[0].evaluated_designs, [[expected]], atol=1e-12)


def test_bayesian_uncertainty_resumes_initial_model_without_mapping_initialization() -> None:
    """A fitted initial model bypasses initial sampling and evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent resuming a fitted Bayesian model from repeating initialization evaluations.
    """
    result = train_bayesian_uncertainty(
        forbidden,
        UNIT_BOX,
        iterations=0,
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
    )
    assert_allclose(result.model.design_samples, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.model.measures, [[0.0], [1.0]], rtol=1e-12, atol=1e-12)
    assert_allclose(result.model.predict([[0.25], [0.75]]).mean, [[0.25], [0.75]], atol=1e-12)
    assert result.initial_designs.shape == (0, 1)


def test_bayesian_uncertainty_writes_progress_to_its_module_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A resumed run without rounds writes only its completion record to the module logger.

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
    The run resumes a fitted model, so it samples and fits nothing at the start, and it has no
    round. The only progress record is therefore the INFO completion record with zero rounds.

    Regression: Prevent Bayesian progress from leaving its module logger, from changing severity,
    or from reporting an initial fit or a round that did not occur.
    """
    caplog.set_level(logging.INFO, logger="designoptpy.surrogate.active_learning")
    train_bayesian_uncertainty(
        forbidden,
        UNIT_BOX,
        iterations=0,
        initial_model=CoordinateSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])),
    )
    records = [r for r in caplog.records if r.name == "designoptpy.surrogate.active_learning"]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "Completed 0 rounds; iterations-completed")
    ]


def test_bayesian_rejects_complex_sampler_output_before_evaluation() -> None:
    """A collaborator cannot silently lose imaginary design coordinates.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent complex sampler coordinates from being silently converted before physical
    evaluation.
    """
    with pytest.raises(ValueError, match="real numeric"):
        train_bayesian_uncertainty(
            forbidden,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5 + 0.1j),
            iterations=0,
        )


def test_basic_active_learning_is_seeded_and_adds_bounded_samples() -> None:
    """Seeded learning retains bounded designs and their measured quadratic values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two iterations add one design each to the three initial designs.

    Regression: Prevent seeded basic learning from changing bounded design choices or their
    measured quadratic responses.
    """

    def measure(x: np.ndarray) -> np.ndarray:
        """Return the squared first coordinate as one response per design row.

        Parameters
        ----------
        x : np.ndarray
            Finite real design matrix, with one row per observation or query.

        Returns
        -------
        np.ndarray
            ``(x[:, 0] ** 2)[:, None]``.
        """
        return (x[:, 0] ** 2)[:, None]

    first, second = (
        train_active(
            lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            measure,
            np.array([[-1.0], [0.0], [1.0]]),
            lower_bounds=np.array([-1.0]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.25]),
            iterations=2,
            candidate_count=40,
            rng=np.random.default_rng(3),
        )
        for _ in range(2)
    )
    assert first.design_samples.shape == (5, 1)
    assert_allclose(first.design_samples, second.design_samples, rtol=0.0, atol=1e-12)
    assert np.all(first.design_samples >= -1.0)
    assert np.all(first.design_samples <= 1.0)
    assert_allclose(first.measures, first.design_samples**2, atol=1e-12)


@pytest.mark.parametrize("form", ["writable", "read_only", "prediction_view"])
def test_basic_learning_accepts_acquisition_buffers_without_mutation(form: str) -> None:
    """Writable, read-only, and prediction-view scores rank the novel design 0.25.

    Parameters
    ----------
    form : str
        Case value: ``'writable'``, ``'read_only'``, ``'prediction_view'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The known design 0.0 has the higher score in the writable and read-only forms.

    Regression: Prevent acquisition ranking from mutating writable, read-only, or prediction-view
    score buffers.
    """
    scores = np.array([10.0, 1.0])
    scores.flags.writeable = form == "writable"
    acquisition = (
        (lambda prediction, *_: prediction.mean[:, 0])
        if form == "prediction_view"
        else (lambda *_: scores)
    )
    result = train_active(
        CoordinateSurrogate,
        response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=1,
        candidate_count=2,
        sampling_function=lambda *_: np.array([[0.0], [0.25]]),
        acquisition_function=acquisition,
    )
    assert_allclose(result.design_samples, [[0.0], [0.25]], atol=1e-12)
    assert_allclose(scores, [10.0, 1.0], atol=1e-12)


def test_basic_active_learning_rejects_invalid_bounds_before_evaluation() -> None:
    """Malformed sampling bounds fail before the expensive evaluator is called.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed basic-learning bounds from reaching physical evaluation.
    """
    with pytest.raises(ValueError, match="bounds"):
        train_active(
            LinearSurrogate,
            forbidden,
            np.array([[0.5]]),
            lower_bounds=np.array([np.nan]),
            upper_bounds=np.array([1.0]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([0.0]),
            iterations=0,
        )


@pytest.mark.parametrize(
    ("control", "value"),
    [("iterations", True), ("candidate_count", 1.5), ("iterations", -1), ("candidate_count", 0)],
)
def test_basic_integer_controls_are_rejected_before_evaluation(
    control: str, value: bool | float | int
) -> None:
    """Invalid required integer settings cannot reach an expensive measurement callback.

    Parameters
    ----------
    control : str
        Case value: ``'iterations'``, ``'candidate_count'``.
    value : bool | float | int
        Case value: ``True``, ``1.5``, ``-1``, ``0``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each case checks one rule. A Boolean is not a count, and a count must be an integer. The
    iteration count may be zero but not negative. The candidate count must be positive.

    Regression: Prevent invalid integer controls from reaching expensive basic-learning
    measurements.
    """
    options: dict[str, object] = {"iterations": 1, "candidate_count": 2, control: value}
    with pytest.raises(ValueError, match=control):
        train_active(
            CoordinateSurrogate,
            forbidden,
            np.array([[0.0]]),
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([-np.inf]),
            upper_limits=np.array([1]),
            **options,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("retain_trace", [True, False])
def test_bayesian_trainer_counts_requested_rounds_also_without_a_trace(
    retain_trace: bool,
) -> None:
    """``proposal_rounds`` counts every round that requested proposals, with or without a trace.

    Parameters
    ----------
    retain_trace : bool
        Whether the round records are kept.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The initial designs are the endpoints ``0`` and ``1`` of the unit interval. With repeated
    evaluations allowed, each of two rounds proposes a design, so both rounds count and both
    complete. When the sampler returns only the endpoints and the optimizer keeps its starts,
    round 1 has no novel design: it requested proposals, so it counts, but it completes
    nothing and stops the run. With ``max_evaluations=2`` the two initial evaluations use the
    budget, so no round starts.

    Regression: the counter skips the empty round, counts a budget-prevented round, or depends
    on trace retention.
    """
    settings: dict[str, object] = {
        "number_initial_evaluations": 2,
        "model_factory": CoordinateSurrogate,
        "batch_size": 2,
        "initial_sampling_function": endpoint_sampler,
        "sampling_function": endpoint_sampler,
        "optimizer": keep_starts,
        "retain_trace": retain_trace,
        "rng": 5,
    }
    two_rounds = train_bayesian_uncertainty(
        response, UNIT_BOX, iterations=2, allow_repeated_evaluations=True, **settings
    )
    empty_round = train_bayesian_uncertainty(response, UNIT_BOX, iterations=2, **settings)
    no_round = train_bayesian_uncertainty(
        response, UNIT_BOX, iterations=2, max_evaluations=2, **settings
    )
    assert (two_rounds.proposal_rounds, two_rounds.completed_rounds) == (2, 2)
    assert (empty_round.proposal_rounds, empty_round.completed_rounds) == (1, 0)
    assert empty_round.stop_reason == "no-novel-designs"
    assert (no_round.proposal_rounds, no_round.completed_rounds) == (0, 0)
    for result in (two_rounds, empty_round, no_round):
        expected_records = result.proposal_rounds if retain_trace else 0
        assert len(result.iterations) == expected_records


def test_uncertainty_optimizer_reports_each_start() -> None:
    """The SciPy uncertainty optimizer keeps one evidence record per start, in start order.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The acquisition ``1 - (x - 0.7)^2`` has its maximum at ``0.7``. Two starts, ``0.1`` and
    ``0.9``, run two independent bounded solves. Each record holds the endpoint and the
    objective of its start, so its row equals the batch row. The combined counts are sums over
    the starts, and the combined flag is the conjunction of the start flags, so the trial
    evidence must add up to the combined evidence.

    Regression: per-start evidence lost or misaligned.
    """
    result = scipy_uncertainty_optimizer(
        lambda x: 1.0 - (x[:, 0] - 0.7) ** 2,
        UNIT_BOX,
        np.array([[0.1], [0.9]]),
        np.random.default_rng(0),
    )
    assert result.trials is not None
    assert len(result.trials) == 2
    assert result.objective is not None
    for row, trial in enumerate(result.trials):
        np.testing.assert_array_equal(trial.designs, result.designs[row : row + 1])
        assert trial.objective is not None
        assert trial.objective[0] == result.objective[row]
        assert trial.trials is None
    assert sum(trial.predictor_rows or 0 for trial in result.trials) == result.predictor_rows
    assert (
        sum(trial.optimizer_iterations or 0 for trial in result.trials)
        == result.optimizer_iterations
    )
    assert tuple(code for trial in result.trials for code in trial.status_codes) == (
        result.status_codes
    )
    assert result.converged is all(trial.converged for trial in result.trials)


def test_bayesian_trainer_keeps_per_start_evidence_of_every_measure_and_round() -> None:
    """Every round record keeps the per-start optimizer evidence of every measure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A two-output mapping with ``batch_size=3`` runs three starts per measure and round, so
    every selection of both rounds keeps three trial records. A coordinate-only optimizer
    returns a plain matrix, so it reports no evidence and the selection keeps ``None``.

    Regression: the per-start records are dropped by the trainer, or a coordinate-only
    optimizer is reported as if it had evidence.
    """

    def mapping(designs: FloatArray) -> MappingResult:
        """Return the outputs ``x`` and ``1 - x``.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample.

        Returns
        -------
        MappingResult
            Two performance columns and no physical feasibility measure.
        """
        return MappingResult(np.column_stack((designs[:, 0], 1.0 - designs[:, 0])), None, {})

    def deviation(samples: FloatArray, columns: int) -> FloatArray:
        """Return the smooth deviations ``1 + x (1 - x)`` of both outputs.

        Parameters
        ----------
        samples : FloatArray
            Finite sample coordinates, with one row per design.
        columns : int
            Requested number of response columns.

        Returns
        -------
        FloatArray
            One deviation column per requested output.
        """
        values = 1.0 + samples[:, 0] * (1.0 - samples[:, 0])
        return np.repeat(values[:, None], columns, axis=1)

    settings: dict[str, object] = {
        "iterations": 2,
        "number_initial_evaluations": 2,
        "model_factory": lambda: CoordinateSurrogate(deviation),
        "allow_repeated_evaluations": True,
        "batch_size": 3,
        "initial_sampling_function": endpoint_sampler,
        "sampling_function": endpoint_sampler,
        "rng": 7,
    }
    result = train_bayesian_uncertainty(mapping, UNIT_BOX, **settings)
    assert len(result.iterations) == 2
    for record in result.iterations:
        assert len(record.selections) == 2
        for selection in record.selections:
            assert selection.optimizer_result is not None
            assert selection.optimizer_result.trials is not None
            assert len(selection.optimizer_result.trials) == 3
    plain = train_bayesian_uncertainty(mapping, UNIT_BOX, optimizer=keep_starts, **settings)
    assert all(
        selection.optimizer_result is None
        for record in plain.iterations
        for selection in record.selections
    )
