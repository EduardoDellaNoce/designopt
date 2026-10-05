"""Test physical evaluation eligibility and candidate sizing at public learning boundaries.

Known-coordinate ledgers contain no responses. Controlled evaluators expose which designs
receive physical observations. Formula predictors isolate selection from fitting products.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import MappingResult
from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.active_learning import train_active, train_bayesian_uncertainty
from designopt.surrogate.learning_boundaries import (
    _eligible_evaluation_rows,
    _initial_novel_sample,
    _validated_evaluation_ledger,
)
from designopt.surrogate.models import Prediction
from designopt.surrogate.top_down import (
    CandidateRequest,
    CandidateSelection,
    train_top_down,
    train_top_down_mapping,
)


@dataclass
class FormulaSurrogate:
    """Retain observations and predict the analytic response one plus twice x."""

    design_samples: FloatArray | None = None
    measures: FloatArray | None = None
    drop_old_rows: bool = False

    def fit(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Retain supplied observations without numerical fitting."""
        self.design_samples = designs.copy()
        self.measures = measures.copy()
        return self

    def update(self, designs: FloatArray, measures: FloatArray) -> FormulaSurrogate:
        """Optionally retain only the latest fit rows to exercise ledger independence."""
        if self.drop_old_rows:
            return FormulaSurrogate(drop_old_rows=True).fit(designs, measures)
        return FormulaSurrogate().fit(
            np.vstack((self.design_samples, designs)), np.vstack((self.measures, measures))
        )

    def predict(self, designs: FloatArray) -> Prediction:
        """Return finite affine means and positive constant latent uncertainty."""
        columns = 1 if self.measures is None else self.measures.shape[1]
        mean = np.tile(1 + 2 * designs[:, :1], (1, columns))
        return Prediction(mean, np.ones_like(mean), uncertainty_kind="latent")


class ObservedMapping:
    """Evaluate the analytic response and retain physically observed designs."""

    def __init__(self) -> None:
        self.observed: list[FloatArray] = []

    def response(self, designs: FloatArray) -> MappingResult:
        """Record actual design rows and return one plus twice the first coordinate."""
        self.observed.append(designs.copy())
        return MappingResult(1 + 2 * designs[:, :1], None)

    def measure(self, designs: FloatArray) -> FloatArray:
        """Provide the same physical response for the scalar-measure API."""
        result = self.response(designs).performance
        assert result is not None
        return result


def fixed_initial(box: Box, count: int, rng: np.random.Generator, **options: object) -> FloatArray:
    """Propose both known endpoints and one novel midpoint."""
    return np.array([[0.0], [0.5], [1.0]])


@pytest.mark.parametrize("workflow", ["topdown", "bayesian", "active"])
def test_initial_known_endpoints_do_not_receive_physical_evaluations(workflow: str) -> None:
    """Only the midpoint is evaluated; its analytic response is two."""
    mapping = ObservedMapping()
    known = np.array([[0.0], [1.0]])
    common = {"initial_evaluation_ledger": known, "iterations": 0}
    if workflow == "topdown":
        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0,
            4,
            model_type="point-prediction",
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=fixed_initial,
            logging_level="off",
            **common,
        )
    elif workflow == "bayesian":
        result = train_bayesian_uncertainty(
            mapping,
            Box([0], [1]),
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=fixed_initial,
            logging_level="off",
            **common,
        )
    else:
        result = train_active(
            FormulaSurrogate,
            mapping.measure,
            np.array([[0.0], [0.5], [1.0]]),
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([0]),
            upper_limits=np.array([4]),
            **common,
        )
    assert_allclose(np.vstack(mapping.observed), [[0.5]], atol=1e-12)
    assert_allclose(result.measures, [[2.0]], atol=1e-12)
    assert_allclose(result.evaluation_ledger, [[0.0], [1.0], [0.5]], atol=1e-12)
    assert result.evaluated_rows == 1


@pytest.mark.parametrize("workflow", ["topdown", "bayesian", "active"])
def test_exhausted_initial_ledger_returns_unavailable_model(workflow: str) -> None:
    """Known coordinates provide no response values and cannot fit a new model."""
    mapping = ObservedMapping()
    known = np.array([[0.0], [0.5], [1.0]])
    common = {"initial_evaluation_ledger": known, "iterations": 4}
    if workflow == "topdown":
        result = train_top_down_mapping(
            mapping,
            np.array([0.0]),
            np.array([1.0]),
            0,
            4,
            model_type="point-prediction",
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=fixed_initial,
            logging_level="off",
            **common,
        )
    elif workflow == "bayesian":
        result = train_bayesian_uncertainty(
            mapping,
            Box([0], [1]),
            model_factory=lambda **kwargs: FormulaSurrogate(),
            number_initial_evaluations=3,
            initial_sampling_function=fixed_initial,
            logging_level="off",
            **common,
        )
    else:
        result = train_active(
            FormulaSurrogate,
            mapping.measure,
            known,
            lower_bounds=np.array([0]),
            upper_bounds=np.array([1]),
            lower_limits=np.array([0]),
            upper_limits=np.array([4]),
            **common,
        )
    assert result.model is None
    assert result.stop_reason == "no_novel_designs"
    assert not mapping.observed
    assert result.design_samples.shape[0] == 0
    assert result.measures.shape[0] == 0
    assert result.evaluated_rows == 0
    assert result.model_fits == 0


def test_default_random_count_adapts_before_small_budget_acquisition() -> None:
    """An omitted Python thousand-row request reaches acquisition under a small cap."""
    mapping = ObservedMapping()
    result = train_top_down_mapping(
        mapping,
        np.zeros(20),
        np.ones(20),
        0,
        4,
        model_type="point-prediction",
        model_factory=lambda **kwargs: FormulaSurrogate(),
        number_initial_evaluations=2,
        initial_sampling_function=lambda box, count, rng: np.vstack((np.zeros(20), np.ones(20))),
        sampling_limits_options={
            "sampling_function": lambda box, count, rng: np.full((count, 20), 0.5)
        },
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=16384),
        iterations=1,
        logging_level="off",
    )
    assert result.effective_options is not None
    budget = result.effective_options.route_options["candidate_budget"]
    assert budget["effective_count"] < budget["requested_count"]
    assert budget["estimated_bytes"] < 16384
    assert_allclose(result.iterations[0].selected_designs, np.full((1, 20), 0.5), atol=1e-12)


def test_explicit_random_count_rejects_before_physical_initialization() -> None:
    """Explicit counts keep strict byte checks instead of being silently reduced."""
    mapping = ObservedMapping()
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        train_top_down_mapping(
            mapping,
            np.zeros(20),
            np.ones(20),
            0,
            4,
            model_type="point-prediction",
            point_candidate_count=1000,
            model_factory=lambda **kwargs: FormulaSurrogate(),
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=16384),
            iterations=1,
            logging_level="off",
        )
    assert not mapping.observed


def test_narrow_random_sampler_cap_rejects_before_physical_initialization() -> None:
    """A route-specific byte cap remains effective before the first physical row."""
    mapping = ObservedMapping()
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        train_top_down_mapping(
            mapping,
            np.zeros(20),
            np.ones(20),
            0,
            4,
            model_type="point-prediction",
            point_candidate_count=1000,
            model_factory=lambda **kwargs: FormulaSurrogate(),
            sampling_limits_options={
                "resource_policy": ResourceBudgetPolicy(maximum_memory_estimate_bytes=16384)
            },
            iterations=1,
            logging_level="off",
        )
    assert not mapping.observed


def test_top_down_preserves_repeated_observations_selected_in_one_batch() -> None:
    """Repeat-enabled updates evaluate both explicitly selected midpoint observations."""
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


def test_bayesian_ledger_remembers_rows_discarded_by_model_updates() -> None:
    """An initial endpoint remains known after the predictor retains only a midpoint."""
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
        optimizer=lambda acquisition, box, starts, rng: starts.copy(),
        iterations=2,
        logging_level="off",
    )
    assert_allclose(np.vstack(mapping.observed), [[0], [1], [0.5]], atol=1e-12)
    assert result.stop_reason == "no_novel_designs"
    assert_allclose(result.evaluation_ledger, [[0], [1], [0.5]], atol=1e-12)


def test_eligibility_and_initial_sampling_do_not_invent_ledger_responses() -> None:
    """Known endpoints are filtered, while repeat-enabled observations remain intact."""
    known = _validated_evaluation_ledger(np.array([[0.0], [1.0]]), Box([0], [1]))
    proposals = np.array([[0.0], [0.5], [0.5], [1.0]])
    assert_allclose(_eligible_evaluation_rows(proposals, known, False), [[0.5]], atol=1e-12)
    assert_allclose(_eligible_evaluation_rows(proposals, known, True), proposals, atol=1e-12)
    selected = _initial_novel_sample(
        fixed_initial, Box([0], [1]), 3, np.random.default_rng(0), None, known, False
    )
    assert_allclose(selected, [[0.5]], atol=1e-12)
    with pytest.raises(ValueError, match="initial_evaluation_ledger"):
        _validated_evaluation_ledger(np.array([[np.inf]]), Box([0], [1]))


@pytest.mark.parametrize("workflow", ["topdown", "topdown_mapping", "bayesian"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_narrowed_proposal_box_retains_broader_observations(workflow: str, iterations: int) -> None:
    """Resume broader fitted data and evaluate only a novel in-box design.

    Parameters
    ----------
    workflow : str
        Public regression-training route under test.
    iterations : int
        Zero checks passive resume. One checks bounded new evaluation.

    Notes
    -----
    Old coordinates retain valid response evidence after proposal bounds narrow.
    The evaluation ledger suppresses a known in-box design absent from the fit.
    """
    mapping = ObservedMapping()
    model = FormulaSurrogate().fit(np.array([[0.0], [1.0]]), np.array([[1.0], [3.0]]))
    box = Box([0.25], [0.75])
    known = np.array([[-1.0], [0.5], [2.0]])
    common = {
        "initial_model": model,
        "initial_evaluation_ledger": known,
        "iterations": iterations,
    }

    def select(request: CandidateRequest) -> CandidateSelection:
        """Return known and novel bounded designs for eligibility filtering."""
        return CandidateSelection(np.array([[0.5], [0.6]]), np.array([2.0, 1.0]))

    if workflow == "topdown":
        result = train_top_down(
            FormulaSurrogate,
            mapping.measure,
            np.empty((0, 1)),
            box,
            lower_limits=0,
            upper_limits=4,
            limit_strategy=select,
            **common,
        )
    elif workflow == "topdown_mapping":
        result = train_top_down_mapping(
            mapping,
            box.lower,
            box.upper,
            0,
            4,
            limit_strategy=select,
            logging_level="off",
            **common,
        )
    else:
        result = train_bayesian_uncertainty(
            mapping,
            box,
            batch_size=2,
            sampling_function=lambda box, count, rng: np.array([[0.5], [0.6]]),
            optimizer=lambda acquisition, box, starts, rng: starts.copy(),
            logging_level="off",
            **common,
        )
    expected_designs = [[0.0], [1.0]] if iterations == 0 else [[0.0], [1.0], [0.6]]
    expected_ledger = [-1.0, 0.0, 0.5, 1.0, 2.0]
    if iterations:
        expected_ledger.insert(3, 0.6)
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
        Public regression-training route under test.

    Notes
    -----
    Historical responses remain usable. New observations must respect proposal bounds.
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
                logging_level="off",
            )
    assert not mapping.observed
