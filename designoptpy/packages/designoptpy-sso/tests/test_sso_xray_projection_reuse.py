# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the optional copy of X-Ray projections whose sampling box did not change."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core.geometry import Box
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


def _counting_domain(*, reuse: bool) -> tuple[XRayDomain, list[int], list[int]]:
    """Build a three-variable model domain that counts its model rows and sampler calls.

    Parameters
    ----------
    reuse : bool
        Value of the domain option ``reuse_unchanged_projections``.

    Returns
    -------
    tuple[XRayDomain, list[int], list[int]]
        The domain with the pairs ``(0, 1)``, ``(0, 2)``, and ``(1, 2)`` and four samples per
        pair; a one-entry list with the model rows evaluated so far; and a list with the
        sample count of each sampler call.

    Notes
    -----
    The model returns the first coordinate as its raw measure, so its responses do not depend
    on the bounds. The sampler draws uniform rows inside the box that it receives.
    """
    model_rows = [0]
    sampler_calls: list[int] = []

    def model(samples: np.ndarray) -> np.ndarray:
        """Return the first coordinate of each row and count the rows."""
        model_rows[0] += len(samples)
        return samples[:, :1]

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``count`` uniform rows inside ``box`` and record the call."""
        sampler_calls.append(count)
        return rng.uniform(box.lower, box.upper, (count, box.dimension))

    domain = XRayDomain(
        model,
        tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
        (QuantityOfInterest("q", upper=0.5),),
        desired_pairs=((0, 1), (0, 2), (1, 2)),
        number_samples_per_plot=4,
        sampling_method=sampler,
        reuse_unchanged_projections=reuse,
    )
    return domain, model_rows, sampler_calls


def _edit_box_upper(domain: XRayDomain, variable: int, value: float) -> None:
    """Set the solution-box upper bound of one variable.

    Parameters
    ----------
    domain : XRayDomain
        Domain to edit in place.
    variable : int
        Zero-based variable index.
    value : float
        New upper bound inside the design space and above the lower box bound.

    Returns
    -------
    None
        No return value.
    """
    records = list(domain.variables)
    records[variable] = replace(records[variable], box_upper=value)
    domain.set_design_variables(records)


def test_box_edit_copies_only_the_pairs_whose_sampling_box_did_not_change() -> None:
    """Copy the pairs that show the edited variable and evaluate only the other pairs.

    Returns
    -------
    None
        Assertions protect the reduced sampler and model work, the copied rows, the current
        bounds of each record, and the provenance of the copied pairs.

    Regression: a reuse that copies a pair whose sampling box changed, keeps stale bounds, or
    hides which run drew the copied samples.

    Notes
    -----
    A pair samples its two coordinates over the design space and the third inside the box.
    An edit of the box of ``x`` therefore changes only the sampling box of ``(1, 2)``.
    """
    domain, model_rows, sampler_calls = _counting_domain(reuse=True)
    session = XRaySession(domain)
    first = session.compute_projections(rng=1)
    session.commit_result(first)
    _edit_box_upper(domain, 0, 0.7)
    model_rows[0], sampler_calls[:] = 0, []

    second = session.compute_projections(rng=2)

    assert sampler_calls == [4]
    assert model_rows[0] == 4
    assert second.work_plan.copied_pair_count == 2
    assert second.work_plan.evaluation_count == 4
    for old, new in zip(first.projections[:2], second.projections[:2], strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.performance_deficit, old.performance_deficit)
    assert all(item.solution_box == domain.solution_box for item in second.projections)
    assert np.all(second.projections[2].samples[:, 0] <= 0.7)
    (source,) = second.reused
    assert source.pairs == ((0, 1), (0, 2))
    assert source.initial_rng_state == first.initial_rng_state
    session.commit_result(second)
    reused = cast(list[dict[str, object]], session.session_record()["projection_reused"])
    assert reused[0]["pairs"] == [[0, 1], [0, 2]]
    assert session.is_current()


@pytest.mark.parametrize(
    "case", ["option off", "no bound edit", "limit edit", "batch option edit"]
)
def test_projection_reuse_needs_the_option_and_a_bound_only_edit(case: str) -> None:
    """Draw and evaluate every pair unless the option is on and only bounds changed.

    Parameters
    ----------
    case : str
        ``"option off"`` edits a box bound with the default option. ``"no bound edit"``
        updates with the option on and no edit. ``"limit edit"`` changes a quantity limit
        together with a box bound. ``"batch option edit"`` turns on ``batch_across_pairs``
        together with a box bound, so the evaluation options of the run differ.

    Returns
    -------
    None
        Assertions protect the full evaluation and an empty reuse record.

    Regression: a default update that copies earlier samples, a copy after an input edit
    that changes the responses or labels of the retained rows, or a copy from a run whose
    recorded evaluation options differ from those of the result.
    """
    domain, model_rows, sampler_calls = _counting_domain(reuse=case != "option off")
    session = XRaySession(domain)
    session.evaluate_projections(rng=1)
    if case != "no bound edit":
        _edit_box_upper(domain, 0, 0.7)
    if case == "limit edit":
        domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=0.4)])
    if case == "batch option edit":
        domain.configure(batch_across_pairs=True)
    model_rows[0], sampler_calls[:] = 0, []

    result = session.compute_projections(rng=2)

    assert sampler_calls == [4, 4, 4]
    assert model_rows[0] == 12
    assert result.reused == ()
    assert result.work_plan.copied_pair_count == 0
