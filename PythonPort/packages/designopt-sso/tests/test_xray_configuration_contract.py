"""Check result-bound X-Ray configuration declarations and custom evaluators.

Use literal affine models to detect coefficient edits without treating runtime evidence
as changed input. Commitment and export preserve the producing input record.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from designopt.sso import BoxSsoOptions, DesignEvaluation
from designopt.sso._xray_evaluator import QoiMaskEvaluator
from designopt.sso.evaluation import MappingEvaluator
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


class _Evaluator:
    """Declare one offset while keeping counted work and cache as runtime state."""

    def __init__(self, offset: float = -1) -> None:
        """Store a response offset and initialize runtime evidence."""
        self.offset = offset
        self.count = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the only result-affecting input."""
        return {"offset": self.offset}, type(self) is _Evaluator

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return a literal offset deficit and update runtime evidence."""
        self.count += len(samples)
        self.cache = samples.copy()
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


class _ClonedEvaluator(_Evaluator):
    """Provide independently configured offset copies."""

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the offset for this exact cloneable model."""
        return {"offset": self.offset}, type(self) is _ClonedEvaluator

    def clone_configuration(self) -> _ClonedEvaluator:
        """Return an independent offset model with fresh runtime evidence."""
        return _ClonedEvaluator(self.offset)


class _OverrideEvaluator(MappingEvaluator):
    """Override mapped evaluation without providing a subclass clone."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return literal deficit -7 instead of the inherited mapping response."""
        return DesignEvaluation(np.full((len(samples), 1), -7.0), np.empty((len(samples), 0)))


def _domain(evaluator: object) -> XRayDomain:
    """Declare a two-variable unit box and two-row projection workload."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def test_snapshot_preserves_subclass_override_without_certifying_unknown_inputs() -> None:
    """An inherited evaluator clone cannot downgrade custom evaluation to its base model."""
    domain = _domain(_OverrideEvaluator(lambda samples: samples[:, :1]))
    snapshot = domain.snapshot()
    np.testing.assert_allclose(
        snapshot.evaluator.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[-7]], atol=1e-12
    )
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    np.testing.assert_allclose(
        session.evaluation_data[0].performance_deficit, [[-7], [-7]], atol=1e-12
    )
    assert not session.result_configuration_status()["provenance_verifiable"]


def test_declared_clone_preserves_frozen_response_after_source_edit() -> None:
    """Independent model input copies preserve the offset accepted at snapshot time."""
    model = _ClonedEvaluator()
    snapshot = _domain(model).snapshot()
    model.offset = 3
    np.testing.assert_allclose(
        snapshot.evaluator.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[-1]], atol=1e-12
    )
    np.testing.assert_allclose(
        model.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[3]], atol=1e-12
    )


def test_runtime_counter_and_cache_updates_accept_verified_results() -> None:
    """A model's own counted evaluations do not invalidate its declared configuration."""
    model = _Evaluator()
    session = XRaySession(_domain(model))
    session.evaluate_projections(rng=np.random.default_rng(2))
    status = session.result_configuration_status()
    assert model.count > 0
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]
    np.testing.assert_allclose(
        session.evaluation_data[0].performance_deficit, [[-1], [-1]], atol=1e-12
    )


def test_model_input_edit_rejects_completed_result_without_domain_assignment() -> None:
    """Changing a declared offset makes an already computed result obsolete."""
    model = _ClonedEvaluator()
    domain = _domain(model)
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(3))
    revision = domain.revision
    model.offset = 2
    assert domain.revision == revision
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_input_edit_during_evaluation_rejects_partial_evidence() -> None:
    """A declared input changed by evaluation cannot become an accepted producing record."""

    class EditingEvaluator(_Evaluator):
        """Edit the declared offset after evaluating a batch."""

        def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
            """Declare this controlled evaluator's input."""
            return {"offset": self.offset}, True

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the previous response and then edit its input."""
            result = super().evaluate(samples)
            self.offset = 3
            return result

    session = XRaySession(_domain(EditingEvaluator()))
    with pytest.raises(ValueError, match="stale"):
        session.evaluate_projections(rng=np.random.default_rng(4))
    assert not session.projections


def test_export_rejects_new_model_inputs_and_keeps_producing_status(tmp_path: Path) -> None:
    """Both archive and table exports detect edits hidden from the domain revision."""
    model = _Evaluator()
    session = XRaySession(_domain(model))
    session.evaluate_projections(rng=np.random.default_rng(5))
    with np.load(session.export_npz(tmp_path / "before.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
    assert record["projection_freshness"]["provenance_verifiable"]
    model.offset = 4
    record = session.session_record()
    assert record["projection_status"] == "stale"
    assert record["projection_freshness"]["inputs_changed"]
    with pytest.raises(ValueError, match="stale projection"):
        session.export_results_table(tmp_path / "after.csv")
    with pytest.raises(ValueError, match="stale projection"):
        session.export_npz(tmp_path / "after.npz")


def test_missing_producing_record_is_separate_from_matching_unknown_state() -> None:
    """Unknown callbacks with accepted evidence differ from absent producing evidence."""
    session = XRaySession(_domain(lambda samples: np.full((len(samples), 1), 0.5)))
    missing = session.result_configuration_status()
    assert not missing["producing_inputs_available"]
    assert not missing["results_are_stale"]
    session.evaluate_projections(rng=np.random.default_rng(6))
    accepted = session.result_configuration_status()
    assert accepted["producing_inputs_available"]
    assert accepted["inputs_match"]
    assert not accepted["provenance_verifiable"]
    assert not accepted["results_are_stale"]


def test_color_edits_preserve_projection_and_optimizer_exports(tmp_path: Path) -> None:
    """Display color cannot invalidate accepted projection or optimization evidence.

    Compute a small accepted box and sample its projections. Export both after a
    color edit. Numerical declarations exclude color because it changes no deficits.
    """
    domain = _domain(_Evaluator())
    session = XRaySession(domain)
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
        rng=np.random.default_rng(9),
    )
    session.evaluate_projections(rng=np.random.default_rng(10))
    domain.update_quantities_of_interest_color_when_violated((0, 1, 0), 0)
    with np.load(session.export_npz(tmp_path / "colors.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
        np.testing.assert_allclose(
            archive["projection_0_performance_deficit"], [[-1], [-1]], atol=1e-12
        )
    assert record["projection_status"] == "current"
    assert record["optimization_status"] == "current"
    np.testing.assert_allclose(
        record["quantities_of_interest"][0]["violation_color"], [0, 1, 0], atol=1e-12
    )


def test_inactive_requirement_preserves_explicit_rejected_rows() -> None:
    """Disabling an ordinary requirement cannot admit an invalid model response."""

    class MixedEvaluator:
        """Return one finite deficit and one explicit rejected row."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Reject first coordinates above 0.5 and return finite deficit otherwise."""
            performance = np.full((len(samples), 1), 0.2)
            performance[samples[:, 0] > 0.5] = np.inf
            return DesignEvaluation(performance, np.empty((len(samples), 0)))

    evaluator = QoiMaskEvaluator(MixedEvaluator(), np.array([False]))
    result = evaluator.evaluate(np.array([[0.25], [0.75]]))
    np.testing.assert_array_equal(np.isneginf(result.performance_deficit), [[True], [False]])
    np.testing.assert_array_equal(np.isposinf(result.performance_deficit), [[False], [True]])
    np.testing.assert_array_equal(result.model_rejected, [False, True])


def test_session_projection_exports_model_rejection_separately(tmp_path: Path) -> None:
    """An inactive ordinary requirement cannot erase rejected-row evidence in session results."""

    class MixedEvaluator:
        """Return a finite deficit first and an explicitly rejected second row."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Produce a controlled mixed batch whose rows remain associated with their samples."""
            return DesignEvaluation(np.array([[0.2], [np.inf]]), np.empty((len(samples), 0)))

    domain = _domain(MixedEvaluator())
    domain.update_quantities_of_interest_active_status(False, 0)
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(8))
    projection = session.projections[0]
    np.testing.assert_array_equal(projection.model_rejected, [False, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0])
    np.testing.assert_array_equal(projection.is_good, [True, False])
    with np.load(session.export_npz(tmp_path / "rejected.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["projection_0_model_rejected"], [False, True])
