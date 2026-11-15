# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the relabel of retained X-Ray samples after a limit or activation edit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core import DesignEvaluation
from designoptpy.sso.evaluation import evaluate
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


class _OwnLimits:
    """Return deficits directly, so the evaluator owns its limits.

    The deficit of each row is its first coordinate minus 0.5.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one performance deficit column and no physical column.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, 2)
            Finite design rows.

        Returns
        -------
        DesignEvaluation
            Deficits ``x - 0.5`` and an empty physical deficit matrix.
        """
        return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))


def _domain(evaluator: object, model_rows: list[int]) -> XRayDomain:
    """Build a two-variable domain whose measure is the first coordinate.

    Parameters
    ----------
    evaluator : object
        Evaluator, or ``None`` for a raw-measure function that counts its rows in
        ``model_rows``.
    model_rows : list[int]
        One-entry list that the raw-measure function increases by its row count.

    Returns
    -------
    XRayDomain
        Domain with the quantity ``q`` (upper limit 0.5) and 50 samples per pair.
    """

    def measure(samples: np.ndarray) -> np.ndarray:
        """Return the first coordinate of each row and count the rows."""
        model_rows[0] += len(samples)
        return samples[:, :1]

    return XRayDomain(
        measure if evaluator is None else evaluator,
        (DesignVariable("x", 0.0, 1.0, 0.2, 0.8), DesignVariable("y", 0.0, 1.0, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=50,
    )


def test_relabel_after_a_limit_edit_matches_a_new_evaluation_of_the_same_rows() -> None:
    """Convert the retained measures with the new limit and label them without a model call.

    Returns
    -------
    None
        Assertions protect the zero model rows, the deficits and labels of the new limit, the
        retained samples and model-run provenance, and the current freshness status.

    Regression: a relabel that keeps the old deficits, calls the model, or reports its labels
    as a new model run.
    """
    model_rows = [0]
    domain = _domain(None, model_rows)
    session = XRaySession(domain)
    first = session.compute_projections(rng=1)
    session.commit_result(first)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=0.3)])
    assert not session.is_current()
    model_rows[0] = 0

    second = session.compute_relabeled_projections(rng=2)

    assert model_rows[0] == 0
    (old,), (new,) = first.projections, second.projections
    assert_array_equal(new.samples, old.samples)
    expected = evaluate(domain.limit_evaluator(), old.samples)
    assert_array_equal(new.performance_deficit, expected.performance_deficit)
    assert_array_equal(new.is_good, old.samples[:, 0] <= 0.3)
    assert second.relabel is not None and second.relabel.scope == "labels_and_limits"
    assert second.initial_rng_state == first.initial_rng_state
    assert second.work_plan == first.work_plan
    session.commit_result(second)
    assert session.is_current()
    assert session.session_record()["projection_relabel"] != {"state": "unavailable"}


@pytest.mark.parametrize("edit", ["activation", "owned limit", "box bound"])
def test_relabel_accepts_only_limit_and_activation_edits(edit: str) -> None:
    """Relabel after an activation edit; refuse an owned-limit edit and a bound edit.

    Parameters
    ----------
    edit : str
        ``"activation"`` turns the quantity off. ``"owned limit"`` changes the limit of an
        evaluator that returns its own deficits. ``"box bound"`` moves a solution-box bound.

    Returns
    -------
    None
        Assertions protect the accepted labels-only relabel and the two refusals.

    Regression: a relabel whose deficits ignore a limit that only the model applies, or one
    that keeps samples drawn for other bounds.
    """
    domain = _domain(_OwnLimits(), [0])
    session = XRaySession(domain)
    session.evaluate_projections(rng=1)
    quantity = domain.quantities_of_interest[0]
    if edit == "activation":
        domain.set_quantities_of_interest([replace(quantity, active=False)])
        result = session.compute_relabeled_projections(rng=2)
        assert result.relabel is not None and result.relabel.scope == "labels"
        assert np.all(result.projections[0].is_good)
        return
    if edit == "owned limit":
        domain.set_quantities_of_interest([replace(quantity, upper=0.3)])
    else:
        domain.set_design_variables(
            [replace(domain.variables[0], box_upper=0.7), domain.variables[1]]
        )
    with pytest.raises(ValueError):
        session.compute_relabeled_projections(rng=2)


def test_activation_relabel_after_a_limit_relabel_keeps_the_limit_scope() -> None:
    """Keep the scope ``"labels_and_limits"`` when a later relabel changes only the activation.

    Returns
    -------
    None
        Assertions protect the scope of the second relabel, its session record, the retained
        deficits of the new limit, and the named model run.

    Regression: an activation-only relabel of a limit relabel that reports the scope
    ``"labels"``, which states that the deficits come from the model run, although they come
    from the conversion with the edited limit.
    """
    domain = _domain(None, [0])
    session = XRaySession(domain)
    first = session.compute_projections(rng=1)
    session.commit_result(first)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=0.3)])
    second = session.compute_relabeled_projections(rng=2)
    session.commit_result(second)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])

    third = session.compute_relabeled_projections(rng=3)

    assert third.relabel is not None and third.relabel.scope == "labels_and_limits"
    assert third.relabel.model_configuration == first.producing_configuration
    assert_array_equal(
        third.projections[0].performance_deficit, second.projections[0].performance_deficit
    )
    session.commit_result(third)
    relabel = session.session_record()["projection_relabel"]
    assert isinstance(relabel, dict) and relabel["scope"] == "labels_and_limits"
