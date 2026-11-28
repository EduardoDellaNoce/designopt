# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test shared active-learning rules for evaluation eligibility, budgets, and traces.

The top-down, Bayesian, basic, and classifier trainers share these rules.
An evaluation ledger holds known design coordinates without responses. Controlled
evaluators expose which designs receive physical observations. Formula predictors
isolate selection from fitting.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import MappingResult
from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    BayesianUncertaintyOptions,
    BayesianUncertaintyResult,
    CandidateRequest,
    CandidateSelection,
    ClassificationPredicate,
    ClassificationPrediction,
    GaussianProcessSurrogate,
    LearningStopReason,
    LinearSurrogate,
    Prediction,
    SvmActiveLearningResult,
    TopDownActiveLearningResult,
    find_uncertainty_score,
    train_active,
    train_bayesian_uncertainty,
    train_svm_active,
    train_top_down,
    train_top_down_mapping,
)
from designoptpy.surrogate.active_learning import BayesianUncertaintyIteration
from designoptpy.surrogate.top_down import TopDownIteration

UNIT_BOX = Box([0.0], [1.0])
Result = TopDownActiveLearningResult | BayesianUncertaintyResult | SvmActiveLearningResult


class ResponseModel:
    """Retain observations and predict y = x in every output with unit uncertainty.

    The ``update`` method changes this model in place, so only an independent copy keeps
    earlier state.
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

    def fit(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Own the fitted observations so later updates can change model state.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        ResponseModel
            This instance after accepting the supplied observations.
        """
        self.design_samples = np.asarray(designs, dtype=float).copy()
        self.measures = np.asarray(measures, dtype=float).reshape(self.design_samples.shape[0], -1)
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> ResponseModel:
        """Append newly evaluated rows and refit the retained state.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        ResponseModel
            Append newly evaluated rows and refit the retained state.
        """
        if self.design_samples is None or self.measures is None:
            raise RuntimeError("fit required")
        return self.fit(
            np.vstack((self.design_samples, designs)),
            np.vstack((self.measures, np.asarray(measures, dtype=float).reshape(len(designs), -1))),
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the analytic mean x in every fitted output column with unit uncertainty.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The analytic mean x in every fitted output column with unit uncertainty.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.repeat(np.asarray(designs, dtype=float)[:, :1], columns, axis=1)
        return Prediction(mean, np.ones_like(mean))


@dataclass
class BoundaryClassifier:
    """Retain labels and predict the analytic decision score x - 0.5."""

    design_samples: FloatArray
    labels: BoolArray

    def predict(self, designs: FloatArray) -> ClassificationPrediction:
        """Return finite decision scores and their predicted binary labels.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        ClassificationPrediction
            Boolean labels and signed decision scores, with one entry per query row.
        """
        score = designs[:, 0] - 0.5
        return ClassificationPrediction(score >= 0, score)


def fit_boundary_classifier(
    designs: FloatArray,
    labels: BoolArray,
    two_options: dict[str, int] | None,
    one_options: dict[str, int] | None,
) -> BoundaryClassifier:
    """Retain the supplied observations as the controlled classifier.

    Parameters
    ----------
    designs : FloatArray
        Design coordinates with one row per sample and one column per coordinate.
    labels : BoolArray
        Boolean observation labels aligned with the design rows.
    two_options : dict[str, int] | None
        Optional two-class classifier settings accepted by the trainer protocol.
    one_options : dict[str, int] | None
        Optional one-class classifier settings accepted by the trainer protocol.

    Returns
    -------
    BoundaryClassifier
        Controlled classifier retaining copies of the supplied designs and Boolean labels.
    """
    return BoundaryClassifier(designs.copy(), labels.copy())


@dataclass
class FormulaSurrogate:
    """Retain observations and predict the analytic response 1 + 2x with latent uncertainty."""

    design_samples: FloatArray | None = None
    measures: FloatArray | None = None
    drop_old_rows: bool = False

    def fit(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Retain supplied observations without numerical fitting.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        FormulaSurrogate
            This instance after accepting the supplied observations.
        """
        self.design_samples = designs.copy()
        self.measures = measures.copy()
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Optionally retain only the latest rows to separate the ledger from the fit data.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        measures : FloatArray
            Observed responses aligned with design rows; vectors represent one output.

        Returns
        -------
        FormulaSurrogate
            Optionally retain only the latest rows to separate the ledger from the fit data.
        """
        if self.drop_old_rows:
            return FormulaSurrogate(drop_old_rows=True).fit(designs, measures)
        assert self.design_samples is not None and self.measures is not None
        return FormulaSurrogate().fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return finite affine means and unit latent uncertainty.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            Finite affine means and unit latent uncertainty.
        """
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(1 + 2 * designs[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean), uncertainty_kind="latent")


class ObservedMapping:
    """Evaluate the analytic response 1 + 2x and retain physically observed designs."""

    def __init__(self) -> None:
        """Initialize an empty list of physically evaluated design batches.

        No inputs beyond the instance.

        Returns
        -------
        None
            No return value.
        """
        self.observed: list[FloatArray] = []

    def __call__(self, designs: FloatArray) -> MappingResult:
        """Record actual design rows and return one plus twice the first coordinate.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Record actual design rows and return one plus twice the first coordinate.
        """
        self.observed.append(designs.copy())
        return MappingResult(1 + 2 * designs[:, :1], None)

    def measure(self, designs: FloatArray) -> FloatArray:
        """Provide the same physical response for the scalar-measure interface.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            ``result``.
        """
        result = self(designs).performance
        assert result is not None
        return result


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


def recording_response(evaluated: list[FloatArray]) -> Callable[[FloatArray], FloatArray]:
    """Return the response y = x that appends each evaluated batch to the given list.

    Parameters
    ----------
    evaluated : list[FloatArray]
        Mutable list that receives copies of the physically evaluated design batches.

    Returns
    -------
    Callable[[FloatArray], FloatArray]
        The response y = x that appends each evaluated batch to the given list.
    """

    def measure(designs: FloatArray) -> FloatArray:
        """Record a copy of each evaluated batch and return the first-coordinate response.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            ``designs[:, :1]``.
        """
        evaluated.append(designs.copy())
        return designs[:, :1]

    return measure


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


def paired_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return a two-point pool whose first row is the observed design 0.25.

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
        ``np.resize(np.array([[0.25], [0.75]]), (count, 1))``.
    """
    return np.resize(np.array([[0.25], [0.75]]), (count, 1))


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


@pytest.mark.parametrize("workflow", ["topdown", "bayesian"])
def test_regression_workflows_fit_only_the_finite_selected_rows(workflow: str) -> None:
    """A rejected design leaves the fit, and the unselected measures may hold signed infinities.

    Parameters
    ----------
    workflow : str
        Case value: ``'topdown'``, ``'bayesian'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The initial designs are 0.25, 0.5, and 0.75. The selected performance is x, except +Inf at the
    rejected design 0.75. The training step drops the infinite row, so the linear model fits the
    two finite rows. The initial records keep +Inf. The unused physical feasibility measures
    keep their signed infinities. A batch whose selected values are all infinite has no finite row,
    so the fit raises.

    Regression: Prevent selected infinite rejection signals from entering regression fits or
    losing raw evaluation evidence.
    """

    def signed_signals(designs: FloatArray) -> FloatArray:
        """Return negative infinity below x = 0.5 and positive infinity otherwise.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        FloatArray
            ``np.where(designs[:, :1] < 0.5, -np.inf, np.inf)``, using the controlled values
            described above.
        """
        return np.where(designs[:, :1] < 0.5, -np.inf, np.inf)

    def rejecting_mapping(designs: FloatArray) -> MappingResult:
        """Return response x except rejection above 0.6, together with signed feasibility signals.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            Response x except rejection above 0.6, together with signed feasibility signals.
        """
        performance = np.where(designs[:, :1] > 0.6, np.inf, designs[:, :1])
        return MappingResult(performance, signed_signals(designs))

    def run(mapping: Callable[[FloatArray], MappingResult | FloatArray]) -> Result:
        """Fit the three initial designs of the selected regression route.

        Parameters
        ----------
        mapping : Callable[[FloatArray], MappingResult | FloatArray]
            Physical response callback accepting a sample-major design matrix.

        Returns
        -------
        Result
            ``train_bayesian_uncertainty(mapping, UNIT_BOX, **options)``, using the controlled
            values described above.
        """
        options: dict[str, object] = {
            "model_factory": lambda **kwargs: LinearSurrogate(),
            "number_initial_evaluations": 3,
            "iterations": 0,
            "initial_sampling_function": lambda box, count, rng: np.array([[0.25], [0.5], [0.75]]),
        }
        if workflow == "topdown":
            return train_top_down_mapping(mapping, [0.0], [1.0], **options)  # type: ignore[arg-type]
        return train_bayesian_uncertainty(mapping, UNIT_BOX, **options)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="no finite training samples"):
        run(signed_signals)
    result = run(rejecting_mapping)
    assert_allclose(result.design_samples, [[0.25], [0.5]], atol=1e-12)
    assert_allclose(result.measures, [[0.25], [0.5]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.25], [0.5], [0.75]], atol=1e-12)
    assert result.initial_performance is not None
    assert_allclose(result.initial_performance, [[0.25], [0.5], [np.inf]])
    assert result.initial_physical_feasibility is not None
    assert_allclose(result.initial_physical_feasibility, [[-np.inf], [np.inf], [np.inf]])


def test_top_down_preserves_repeated_observations_selected_in_one_batch() -> None:
    """Repeat-enabled updates evaluate both explicitly selected midpoint observations.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent repeat-enabled batches from deduplicating separate observations at one
    coordinate.
    """
    mapping = ObservedMapping()
    result = train_top_down(
        FormulaSurrogate,
        mapping.measure,
        np.array([[0.0], [1.0]]),
        Box([0], [1]),
        lower_limits=0,
        upper_limits=4,
        iterations=1,
        allow_repeated_evaluations=True,
        limit_strategy=lambda request: CandidateSelection(np.array([[0.5], [0.5]]), np.ones(2)),
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5], [0.5]], atol=1e-12)
    assert result.evaluated_rows == 4


def test_repeat_count_includes_only_known_rows_that_the_budget_evaluates() -> None:
    """Three known proposals and one remaining evaluation give one repeated evaluation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Initialization evaluates the three designs, which leaves one of four evaluations. The strategy
    proposes the same three designs again. The budget truncates the batch to one row, so only one
    known design is evaluated again.

    Regression: Prevent repeat counts from including proposals removed by the evaluation budget.
    """
    designs = np.array([[0.25], [0.5], [0.75]])
    result = train_top_down(
        FormulaSurrogate,
        lambda x: 1.0 + 2.0 * x,
        designs,
        UNIT_BOX,
        upper_limits=4,
        iterations=1,
        individual_limit_cadence=np.inf,
        allow_repeated_evaluations=True,
        max_evaluations=4,
        limit_strategy=lambda request: CandidateSelection(designs),
    )
    record = result.iterations[0]
    assert_allclose(record.selected_designs, [[0.25]], atol=1e-12)
    assert record.repeated_evaluations == 1


def test_bayesian_ledger_remembers_rows_discarded_by_model_updates() -> None:
    """An initial endpoint remains known after the predictor retains only a midpoint.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent model data pruning from erasing the ledger's knowledge of past evaluations.
    """
    mapping = ObservedMapping()
    proposals = iter((np.array([[0.5]]), np.array([[0.0]])))
    result = train_bayesian_uncertainty(
        mapping,
        Box([0], [1]),
        model_factory=lambda **kwargs: FormulaSurrogate(drop_old_rows=True),
        number_initial_evaluations=2,
        initial_sampling_function=lambda box, count, rng: np.array([[0.0], [1.0]]),
        sampling_function=lambda box, count, rng: next(proposals),
        batch_size=1,
        optimizer=keep_starts,
        iterations=2,
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5]], atol=1e-12)
    assert result.stop_reason == "no-novel-designs"
    assert_allclose(result.evaluation_ledger, [[0], [1], [0.5]], atol=1e-12)


@pytest.mark.parametrize("workflow", ["topdown", "topdown_mapping", "bayesian"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_narrowed_proposal_box_retains_broader_observations(workflow: str, iterations: int) -> None:
    """Resume broader fitted data and evaluate only a novel in-box design.

    Parameters
    ----------
    workflow : str
        Case value: ``'topdown'``, ``'topdown_mapping'``, ``'bayesian'``.
    iterations : int
        Case value: ``0``, ``1``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Old coordinates retain valid response evidence after proposal bounds narrow. The ledger starts
    from the retained training rows 0 and 1, outside the new box. Zero iterations check passive
    resume. One iteration checks bounded new evaluation.

    Regression: Prevent narrower proposal bounds from discarding valid historical regression
    observations.
    """
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    box = Box([0.25], [0.75])
    common: dict[str, object] = {
        "initial_model": model,
        "iterations": iterations,
    }

    def select(request: CandidateRequest) -> CandidateSelection:
        """Return one novel bounded design.

        Parameters
        ----------
        request : CandidateRequest
            Candidate request containing the model, bounds, response region, generator, and
            eligibility controls.

        Returns
        -------
        CandidateSelection
            ``CandidateSelection(np.array([[0.6]]), np.array([1.0]))``, using the controlled values
            described above.
        """
        return CandidateSelection(np.array([[0.6]]), np.array([1.0]))

    if workflow == "topdown":
        result = train_top_down(
            FormulaSurrogate,
            mapping.measure,
            np.empty((0, 1)),
            box,
            lower_limits=0,
            upper_limits=4,
            limit_strategy=select,
            **common,  # type: ignore[arg-type]
        )
    elif workflow == "topdown_mapping":
        result = train_top_down_mapping(
            mapping,
            box.lower,
            box.upper,
            0,
            4,
            limit_strategy=select,
            **common,  # type: ignore[arg-type]
        )
    else:
        result = train_bayesian_uncertainty(
            mapping,
            box,
            batch_size=1,
            sampling_function=lambda box, count, rng: np.array([[0.6]]),
            optimizer=keep_starts,
            **common,  # type: ignore[arg-type]
        )
    expected_designs = [[0.0], [1.0]] if iterations == 0 else [[0.0], [1.0], [0.6]]
    expected_ledger = [0.0, 1.0]
    if iterations:
        expected_ledger.insert(1, 0.6)
        assert_allclose(np.vstack(mapping.observed), [[0.6]], atol=1e-12)
    else:
        assert not mapping.observed
    assert_allclose(result.design_samples, expected_designs, atol=1e-12)
    assert_allclose(result.model.predict(np.array([[0.5]])).mean, [[2.0]], atol=1e-12)
    assert_allclose(np.sort(result.evaluation_ledger[:, 0]), expected_ledger, atol=1e-12)
    assert result.evaluated_rows == iterations
    assert result.model_fits == iterations


@pytest.mark.parametrize("workflow", ["topdown", "bayesian"])
def test_narrowed_proposal_box_rejects_new_exterior_candidates(workflow: str) -> None:
    """Reject an exterior proposal before evaluation despite valid broad history.

    Parameters
    ----------
    workflow : str
        Case value: ``'topdown'``, ``'bayesian'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Historical responses remain usable. New observations must respect proposal bounds.

    Regression: Prevent valid broad history from permitting new out-of-box evaluations.
    """
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    box = Box([0.25], [0.75])
    with pytest.raises(ValueError, match="bounds"):
        if workflow == "topdown":
            train_top_down(
                FormulaSurrogate,
                mapping.measure,
                np.empty((0, 1)),
                box,
                initial_model=model,
                lower_limits=0,
                upper_limits=4,
                limit_strategy=lambda *args: CandidateSelection(np.array([[0.9]]), np.array([1.0])),
                iterations=1,
            )
        else:
            train_bayesian_uncertainty(
                mapping,
                box,
                initial_model=model,
                batch_size=1,
                sampling_function=lambda box, count, rng: np.array([[0.5]]),
                optimizer=lambda *args: np.array([[0.9]]),
                iterations=1,
            )
    assert not mapping.observed


@pytest.mark.parametrize("route", ["top", "mapping", "bayesian"])
def test_expensive_evaluation_budget_caps_initialization_at_three(route: str) -> None:
    """Initialization and later rounds together never evaluate a fourth row.

    Parameters
    ----------
    route : str
        Case value: ``'top'``, ``'mapping'``, ``'bayesian'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent initialization from exceeding the total physical-evaluation budget.
    """
    evaluated: list[FloatArray] = []
    measure = recording_response(evaluated)
    if route == "top":
        result = train_top_down(
            LinearSurrogate,
            measure,
            np.linspace(0, 1, 10)[:, None],
            UNIT_BOX,
            iterations=3,
            max_evaluations=3,
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure,
            np.array([0.0]),
            np.array([1.0]),
            model_factory=LinearSurrogate,
            iterations=3,
            max_evaluations=3,
        )
    else:
        result = train_bayesian_uncertainty(
            measure,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            iterations=3,
            max_evaluations=3,
        )
    assert sum(batch.shape[0] for batch in evaluated) == 3
    assert result.evaluated_rows == 3
    assert result.stop_reason == "evaluation-budget"


@pytest.mark.parametrize("repeat", [False, True])
def test_bayesian_resume_charges_only_actual_new_or_opted_in_noisy_rows(repeat: bool) -> None:
    """Resume data is uncharged and default repeated proposals consume no work.

    Parameters
    ----------
    repeat : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent resumed observations or suppressed repeats from consuming new-evaluation
    budget.
    """
    evaluated: list[FloatArray] = []
    result = train_bayesian_uncertainty(
        recording_response(evaluated),
        UNIT_BOX,
        initial_model=GaussianProcessSurrogate(optimize_hyperparameters=False).fit(
            np.array([[0.0], [1.0]]), np.array([[0.0], [1.0]])
        ),
        iterations=5,
        max_evaluations=3,
        batch_size=1,
        sampling_function=lambda box, count, rng: np.zeros((count, 1)),
        optimizer=keep_starts,
        allow_repeated_evaluations=repeat,
    )
    assert sum(batch.shape[0] for batch in evaluated) == (3 if repeat else 0)
    assert result.evaluated_rows == (3 if repeat else 0)
    assert result.stop_reason == ("evaluation-budget" if repeat else "no-novel-designs")


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("route", ["bayesian", "mapping", "svm"])
def test_noisy_initialization_explicitly_preserves_repeated_observations(
    route: str, repeat: bool
) -> None:
    """Only explicit noisy-repeat initialization evaluates all three identical rows.

    Parameters
    ----------
    route : str
        Case value: ``'bayesian'``, ``'mapping'``, ``'svm'``.
    repeat : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent explicit noisy-repeat initialization from discarding repeated observations.
    """
    evaluated: list[FloatArray] = []
    measure = recording_response(evaluated)
    common: dict[str, object] = dict(
        iterations=0,
        number_initial_evaluations=3,
        initial_sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        allow_repeated_evaluations=repeat,
        max_evaluations=3,
    )
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            measure,
            UNIT_BOX,
            model_factory=lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
            **common,  # type: ignore[arg-type]
        )
    elif route == "mapping":
        result = train_top_down_mapping(
            measure,
            np.array([0.0]),
            np.array([1.0]),
            model_factory=LinearSurrogate,
            **common,  # type: ignore[arg-type]
        )
    else:
        result = train_svm_active(
            measure,
            UNIT_BOX,
            None,
            0.5,
            classifier_trainer=fit_boundary_classifier,
            **common,  # type: ignore[arg-type]
        )
    expected = 3 if repeat else 1
    assert result.evaluated_rows == expected
    assert sum(rows.shape[0] for rows in evaluated) == expected


def test_basic_learning_stops_at_the_first_all_known_pool() -> None:
    """A rejected pool consumes a proposal but no new evaluation or accepted-design trace.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent basic learning from continuing after an all-known pool or counting it as
    completed work.
    """
    result = train_active(
        ResponseModel,
        response,
        np.array([[0.0]]),
        lower_bounds=np.array([0]),
        upper_bounds=np.array([1]),
        lower_limits=np.array([-np.inf]),
        upper_limits=np.array([1]),
        iterations=5,
        candidate_count=1,
        sampling_function=lambda *_: np.array([[0.0]]),
    )
    assert result.stop_reason == "no-novel-designs"
    assert result.proposal_rounds == 1
    assert result.evaluated_rows == 1
    assert result.completed_rounds == 0


@pytest.mark.parametrize("route", ["bayesian", "svm"])
def test_empty_round_stops_bayesian_and_svm_learning(route: str) -> None:
    """A round that finds only the known design 0.5 stops with no-novel-designs.

    Parameters
    ----------
    route : str
        Case value: ``'bayesian'``, ``'svm'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The Bayesian and support-vector machine (SVM) trainers stop at their first round without a novel
    design. The round keeps its record, but it evaluated nothing and did not update
    the model, so it is not a completed round. The SVM round first tries its retry pool.

    Regression: Prevent Bayesian or classifier learning from counting empty rounds as updates or
    continuing indefinitely.
    """
    known = np.array([[0.5]])
    result: Result
    if route == "bayesian":
        result = train_bayesian_uncertainty(
            forbidden,
            UNIT_BOX,
            initial_model=ResponseModel().fit(known, known),
            iterations=2,
            batch_size=1,
            sampling_function=lambda box, count, rng: known.copy(),
            optimizer=keep_starts,
        )
    else:
        result = train_svm_active(
            forbidden,
            UNIT_BOX,
            None,
            None,
            initial_model=BoundaryClassifier(known, np.array([True])),
            resume_predicate=ClassificationPredicate("performance", np.nan, np.nan),
            classifier_trainer=fit_boundary_classifier,
            iterations=2,
            candidate_count=1,
            sampling_function=lambda box, count, rng: np.full((count, 1), 0.5),
        )
    assert result.stop_reason is LearningStopReason.NO_NOVEL_DESIGNS
    assert result.completed_rounds == 0
    assert result.evaluated_rows == 0
    assert len(result.iterations) == 1
    assert result.elapsed_seconds is not None and result.elapsed_seconds >= 0.0


def test_top_down_continues_after_a_round_without_novel_designs() -> None:
    """Round 1 finds only the known design 0.5; round 2 still evaluates the novel 0.25.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The top-down cadences can change the sampler, and every round draws new candidates. An empty
    round therefore keeps its record, and the run continues. Only the iteration count ends this
    run.

    Regression: Prevent top-down learning from stopping before a later cadence can find novel
    designs.
    """
    known = np.array([[0.5]])
    proposals = iter((known, np.array([[0.25]])))
    result = train_top_down(
        ResponseModel,
        response,
        np.empty((0, 1)),
        UNIT_BOX,
        initial_model=ResponseModel().fit(known, known),
        upper_limits=1.0,
        iterations=2,
        individual_limit_cadence=np.inf,
        limit_strategy=lambda request: CandidateSelection(next(proposals)),
    )
    assert result.stop_reason == "iterations-completed"
    assert [record.selected_designs.shape[0] for record in result.iterations] == [0, 1]
    assert result.completed_rounds == 1
    assert result.evaluated_rows == 1
    assert_allclose(result.design_samples, [[0.5], [0.25]], atol=1e-12)


def test_records_store_the_canonical_measure_choice() -> None:
    """Option and predicate records store the canonical text of ``measure_choice``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``"PHYSICAL_FEASIBILITY"`` and ``"physicalfeasibility"`` match ``"physical-feasibility"``
    under the wider rule of this selector (case, ``-``, and ``_`` do not count). An integer
    selector stays an integer, and an unknown name lists the canonical names.

    Regression: The records kept the spelling of the caller, so two equal settings printed
    differently.
    """
    options = BayesianUncertaintyOptions(measure_choice="PHYSICAL_FEASIBILITY")
    assert options.measure_choice == "physical-feasibility"
    predicate = ClassificationPredicate("physicalfeasibility", np.array([0.0]), np.array([1.0]))
    assert predicate.measure_choice == "physical-feasibility"
    assert BayesianUncertaintyOptions(measure_choice=2).measure_choice == 2
    names = "'performance', 'solution', 'physical-feasibility', 1, or 2"
    with pytest.raises(ValueError, match=names):
        BayesianUncertaintyOptions(measure_choice="feasibility")


def test_retain_trace_control_requires_a_bool() -> None:
    """Only an exact bool selects whether completed records are stored; 1 is rejected.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent integer trace flags from being silently accepted as Boolean retention
    controls.
    """
    with pytest.raises(TypeError, match="retain_trace"):
        train_top_down(
            ResponseModel,
            response,
            np.array([[0.0]]),
            Box([0], [1]),
            retain_trace=1,  # type: ignore[arg-type]
        )


def test_mapping_streaming_emits_complete_channels_without_retaining_records() -> None:
    """A streamed record keeps every mapping output while the result keeps no record list.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The physical feasibility group has 1000 columns of 2x, so x = 0.75 gives 1.5.

    Regression: Prevent streamed mapping records from dropping performance or physical feasibility
    measures or requiring retained
    trace storage.
    """
    records: list[TopDownIteration] = []

    def mapping(designs: FloatArray) -> tuple[FloatArray, FloatArray, dict[str, str]]:
        """Return performance x, a wide feasibility group, and metadata.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        tuple[FloatArray, FloatArray, dict[str, str]]
            ``(designs[:, :1], np.tile(2.0 * designs[:, :1], (1, 1000)), {'sensor':
            'controlled'})``.
        """
        return designs[:, :1], np.tile(2.0 * designs[:, :1], (1, 1_000)), {"sensor": "controlled"}

    result = train_top_down_mapping(
        mapping,
        np.array([0.0]),
        np.array([1.0]),
        upper_limits=0.5,
        model_factory=lambda **_: ResponseModel(),
        number_initial_evaluations=1,
        iterations=1,
        initial_sampling_function=lambda *_: np.array([[0.0]]),
        limit_strategy=lambda _: CandidateSelection(np.array([[0.75]]), np.ones(1)),
        retain_trace=False,
        trace_sink=records.append,
    )
    assert result.iterations == ()
    assert result.completed_rounds == 1
    # The default full-model policy keeps the final round as a checkpoint without a trace.
    assert result.final_checkpoint is not None
    assert result.final_checkpoint.iteration == 1
    assert_allclose(records[0].performance, [[0.75]], atol=1e-12)
    assert_allclose(records[0].physical_feasibility, np.full((1, 1_000), 1.5), atol=1e-12)
    assert records[0].response_metadata["sensor"] == "controlled"


def test_streamed_learning_matches_retained_learning_outcomes() -> None:
    """No-retained-trace mode preserves selected designs and completed work.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent trace retention policy from changing actual learning decisions or completed
    work.
    """
    streamed: list[BayesianUncertaintyIteration] = []

    def run(
        retain_trace: bool, sink: Callable[[BayesianUncertaintyIteration], None] | None = None
    ) -> BayesianUncertaintyResult:
        """Run the same formula-based candidate problem with either evidence mode.

        Parameters
        ----------
        retain_trace : bool
            Whether to retain iteration records in addition to streaming them.
        sink : Callable[[BayesianUncertaintyIteration], None] | None, default=None
            Optional callback receiving each Bayesian iteration record; None disables streaming.

        Returns
        -------
        BayesianUncertaintyResult
            Run the same formula-based candidate problem with either evidence mode.
        """
        return train_bayesian_uncertainty(
            lambda x: x,
            UNIT_BOX,
            initial_model=ResponseModel().fit(np.array([[0.25]]), np.array([[0.25]])),
            iterations=1,
            batch_size=2,
            sampling_function=paired_sampler,
            optimizer=keep_starts,
            retain_trace=retain_trace,
            trace_sink=sink,
        )

    retained = run(True)
    streamed_result = run(False, streamed.append)
    assert_allclose(streamed_result.design_samples, retained.design_samples, rtol=0.0, atol=1e-12)
    assert streamed_result.iterations == ()
    assert_allclose(streamed[0].evaluated_designs, [[0.75]], atol=1e-12)
    assert streamed_result.completed_rounds == retained.completed_rounds == 1


def test_workflow_callbacks_receive_their_option_mappings() -> None:
    """Bayesian, classifier, and calibration callbacks receive their configured options.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent workflow option mappings from being dropped before collaborator calls.
    """
    calls: list[tuple[str, int]] = []

    def model_factory(*, model_token: int) -> ResponseModel:
        """Record the supplied constructor token and return an unfitted controlled response model.

        Parameters
        ----------
        model_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        ResponseModel
            First-coordinate predictor with the retained observations.
        """
        calls.append(("model", model_token))
        return ResponseModel()

    def sampler(box: Box, count: int, rng: np.random.Generator, *, sample_token: int) -> FloatArray:
        """Record the sampler token and return equally spaced rows across the one-dimensional box.

        Parameters
        ----------
        box : Box
            Finite closed design bounds with matching lower and upper coordinate widths.
        count : int
            Requested number of rows; positive unless the case explicitly checks an empty or invalid
            count.
        rng : np.random.Generator
            Caller-owned NumPy random generator; deterministic fixtures leave it unused.
        sample_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``np.linspace(box.lower[0], box.upper[0], count)[:, None]``, using the controlled values
            described above.
        """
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
        """Record the optimizer token and copy the supplied starts without refinement.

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
        optimizer_token : int
            Integer marker recorded to verify forwarding of this callback's configured option.

        Returns
        -------
        FloatArray
            ``starts.copy()``.
        """
        calls.append(("optimizer", optimizer_token))
        return starts.copy()

    train_bayesian_uncertainty(
        response,
        UNIT_BOX,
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
    train_svm_active(
        response,
        UNIT_BOX,
        0.0,
        1.0,
        iterations=1,
        number_initial_evaluations=2,
        classifier_trainer=fit_boundary_classifier,
        candidate_count=3,
        initial_sampling_function=sampler,
        initial_sampling_options={"sample_token": 47},
        sampling_function=sampler,
        sampling_options={"sample_token": 53},
    )
    find_uncertainty_score(
        response,
        ResponseModel().fit(np.array([[0.0], [0.5], [1.0]]), np.array([[0.0], [0.5], [1.0]])),
        0.0,
        1.0,
        sampling_function=sampler,
        sampling_options={"sample_token": 59},
        number_candidate_samples=5,
        evaluation_batch_size=1,
    )
    assert {
        ("model", 31),
        ("sample", 37),
        ("sample", 41),
        ("optimizer", 43),
        ("sample", 47),
        ("sample", 53),
        ("sample", 59),
    } <= set(calls)
