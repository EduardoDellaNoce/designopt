# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the run-level records of box and component solution space optimization (SSO).

A run record states what the run executed and what it observed as a whole: the requested and
effective options, an optional evaluator snapshot, the operation summary, and the timings of
the final processing. Small fixtures with fixed seeds give the expected values by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Never

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    LeannessPolicy,
    PlanarRegion,
    SsoOperationSummary,
    SsoTerminationReason,
    TrimmingPasses,
    optimize_box,
    optimize_components,
)
from designoptpy.sso.regions import GeometryUnavailableError

_DESIGN_SPACE = Box([-1.0, -1.0], [1.0, 1.0])
_INITIAL_BOX = Box([-0.1, -0.1], [0.1, 0.1])
_TWO_COMPONENTS = ComponentLayout((np.array([0]), np.array([1])), 2)
_UNIT_SPACE = Box([0.0, 0.0], [1.0, 1.0])
_CENTER_BOX = Box([0.4, 0.4], [0.6, 0.6])


def _disk(samples: FloatArray) -> DesignEvaluation:
    """Evaluate the disk requirement ``x1**2 + x2**2 <= 0.5`` without physical requirements.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit ``x1**2 + x2**2 - 0.5`` per row and an empty physical matrix.
    """
    return DesignEvaluation(
        np.sum(samples**2, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
    )


def _all_good(samples: FloatArray) -> DesignEvaluation:
    """Return the satisfied performance deficit ``-1`` for every row, without physical deficits.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit of ``-1`` per row and an empty physical matrix.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _all_bad(samples: FloatArray) -> DesignEvaluation:
    """Return the violated performance deficit ``+1`` for every row, without physical deficits.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs, one per row.

    Returns
    -------
    DesignEvaluation
        One performance deficit of ``+1`` per row and an empty physical matrix.
    """
    return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def test_effective_options_state_the_executed_settings() -> None:
    """Effective options state the derived phase limits, schedules, and clipped rate.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A total of 7 iterations without phase limits gives exploration ``7 // 2 = 3`` and
    consolidation ``7 - 3 = 4``. Without phase schedules, both phases use the default
    ``number_samples`` of 100, which is one constant count. Adaptive growth clips the rate 0.5
    to the default maximum 0.2. A component record with exploration 5 and a total of 3 gives
    consolidation ``max(0, 3 - 5) = 0``, and the stated total becomes ``5 + 0``.

    Regression: the run record cannot state what ran.
    """
    effective = BoxSsoOptions(maximum_iterations=7, growth_rate=0.5).effective_options()
    assert isinstance(effective, BoxSsoOptions)
    assert effective.maximum_exploration_iterations == 3
    assert effective.maximum_consolidation_iterations == 4
    assert effective.maximum_iterations == 7
    assert effective.exploration_samples == effective.consolidation_samples == 100
    assert effective.number_samples == 100
    assert effective.growth_rate == 0.2
    assert effective.effective_options() == effective
    component = ComponentSsoOptions(
        maximum_exploration_iterations=5, maximum_iterations=3
    ).effective_options()
    assert isinstance(component, ComponentSsoOptions)
    assert component.maximum_exploration_iterations == 5
    assert component.maximum_consolidation_iterations == 0
    assert component.maximum_iterations == 5


def test_run_records_keep_requested_and_effective_options() -> None:
    """A run keeps the requested options object and their effective record.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The requested record is returned unchanged, so it can configure a new run. The effective
    record equals the record that :meth:`CommonSsoOptions.effective_options` derives from it:
    exploration 2, consolidation 2, schedules of 8, and the rate clipped to 0.2.

    Regression: the run record drops the request or states settings that did not run.
    """
    options = BoxSsoOptions(maximum_iterations=4, number_samples=8, growth_rate=0.5)
    result = optimize_box(_disk, _INITIAL_BOX, _DESIGN_SPACE, options=options, rng=0)
    assert result.options is options
    assert result.effective_options == options.effective_options()
    assert result.effective_options is not None
    assert result.effective_options.growth_rate == 0.2


@pytest.mark.parametrize("component", [False, True], ids=["box", "component"])
def test_evaluator_snapshot_runs_once_before_the_first_batch(component: bool) -> None:
    """The snapshot function runs once, before any evaluation, and its value is kept.

    Parameters
    ----------
    component : bool
        Whether the run is a component run instead of a box run.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The evaluator counts its calls, and the snapshot returns that count. A snapshot taken
    before the first batch therefore records zero calls, although the run evaluates two
    batches. Without the option, the record holds ``None``. An error of the snapshot function
    propagates, because a run record without the requested snapshot would be incomplete.

    Regression: no snapshot reaches the record, or it describes the evaluator after the run.
    """
    evaluator_calls = 0
    snapshots: list[dict[str, int]] = []

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Count one evaluator call and evaluate the disk requirement.

        Parameters
        ----------
        samples : FloatArray
            Designs of one batch, one per row.

        Returns
        -------
        DesignEvaluation
            Disk deficits of the batch.
        """
        nonlocal evaluator_calls
        evaluator_calls += 1
        return _disk(samples)

    def snapshot(_: object) -> dict[str, int]:
        """Record and return the evaluator call count at the time of the call.

        Parameters
        ----------
        _ : object
            Evaluator of the run; not read.

        Returns
        -------
        dict of str to int
            New record ``{"calls": count}``.
        """
        snapshots.append({"calls": evaluator_calls})
        return snapshots[-1]

    def failing(_: object) -> object:
        """Raise the error that the run must propagate.

        Parameters
        ----------
        _ : object
            Evaluator of the run; not read.

        Returns
        -------
        object
            Never returns.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("snapshot failed")

    def run(snapshot_function: Callable[[object], object] | None) -> object:
        """Run one small box or component search and return its evaluator snapshot.

        Parameters
        ----------
        snapshot_function : callable or None
            ``evaluator_snapshot`` option of the run.

        Returns
        -------
        object
            ``result.evaluator_snapshot`` of the run.
        """
        if component:
            return optimize_components(
                evaluator,
                _INITIAL_BOX,
                _DESIGN_SPACE,
                _TWO_COMPONENTS,
                options=ComponentSsoOptions(
                    maximum_exploration_iterations=1,
                    maximum_consolidation_iterations=1,
                    number_samples=10,
                    evaluator_snapshot=snapshot_function,
                ),
                rng=0,
            ).evaluator_snapshot
        return optimize_box(
            evaluator,
            _INITIAL_BOX,
            _DESIGN_SPACE,
            options=BoxSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=1,
                number_samples=10,
                evaluator_snapshot=snapshot_function,
            ),
            rng=0,
        ).evaluator_snapshot

    recorded = run(snapshot)
    assert recorded is snapshots[0]
    assert snapshots == [{"calls": 0}]
    assert evaluator_calls == 2
    assert run(None) is None
    with pytest.raises(RuntimeError, match="snapshot failed"):
        run(failing)


_CAP_REFUSAL_SUMMARY = SsoOperationSummary(
    total_evaluations=30,
    exploration_evaluations=30,
    consolidation_evaluations=0,
    exploration_iterations=3,
    consolidation_iterations=0,
    total_budget_exhausted=True,
    exploration_budget_exhausted=False,
    consolidation_budget_exhausted=False,
    exploration_iterations_exhausted=True,
    consolidation_iterations_exhausted=False,
    purity_satisfied=False,
    converged_exploration=False,
    converged_consolidation=False,
    last_batch_invalid=False,
    trimming_search_incomplete=False,
)
"""Expected summary of three exploration batches of 10 rows under a total cap of 35 rows."""


def test_operation_summary_reports_cap_refusal_and_exhausted_iterations() -> None:
    """A box run reports a cap that refused a batch before the cap was reached.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three exploration batches of 10 rows use 30 of the 35 rows. The first consolidation batch
    of 10 rows does not fit the remaining 5, so the total cap refuses it and consolidation
    evaluates nothing. The total budget is exhausted although only 30 rows ran. Exploration
    ran its 3 of 3 iterations; consolidation ran 0 of 2. No phase cap exists, every row is
    good, and fixed iterations disable convergence.

    Regression: a cap refusal is invisible when the cap is not reached exactly.
    """
    result = optimize_box(
        _all_good,
        _CENTER_BOX,
        _UNIT_SPACE,
        options=BoxSsoOptions(
            number_samples=10,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=2,
            maximum_function_evaluations=35,
        ),
        rng=0,
    )
    assert result.operation_summary == _CAP_REFUSAL_SUMMARY


def test_operation_summary_marks_a_rolled_back_last_batch_invalid() -> None:
    """A run whose last batch has no acceptable and useful row reports it invalid.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every row is bad, so both exploration batches roll back and the last batch is invalid.
    Exploration ran 2 of 2 iterations. Consolidation has a zero limit, which counts as
    exhausted. No witness remains, so the status is ``no-valid-sample``.

    Regression: an invalid last batch or a zero iteration limit is not reported.
    """
    result = optimize_box(
        _all_bad,
        _CENTER_BOX,
        _UNIT_SPACE,
        options=BoxSsoOptions(
            number_samples=5,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
        ),
        rng=0,
    )
    summary = result.operation_summary
    assert summary is not None
    assert summary.last_batch_invalid
    assert summary.exploration_iterations == 2
    assert summary.exploration_iterations_exhausted
    assert summary.consolidation_iterations_exhausted
    assert result.termination_reason is SsoTerminationReason.NO_VALID_SAMPLE


def test_component_operation_summary_reports_cap_refusal() -> None:
    """A component run reports the cap refusal of the box case with the same counts.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The fixture, schedule, and caps are those of the box case, with two one-variable
    components. The component run admits batches by the same whole-batch rule, so the same
    30 rows run and the total cap refuses the first consolidation batch.

    Regression: component runs omit the operation summary or count other batches.
    """
    result = optimize_components(
        _all_good,
        _CENTER_BOX,
        _UNIT_SPACE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            number_samples=10,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=2,
            maximum_function_evaluations=35,
        ),
        rng=0,
    )
    assert result.operation_summary == _CAP_REFUSAL_SUMMARY


@pytest.mark.parametrize("component", [False, True], ids=["box", "component"])
def test_operation_summary_keeps_the_convergence_of_both_phases(component: bool) -> None:
    """A run that converges in exploration and then in consolidation reports both facts.

    Parameters
    ----------
    component : bool
        Whether the run is a component run with two one-variable components.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every row is good and the growth rate is zero, so no grown region changes and no row is
    trimmed. Exploration converges at its first geometry comparison: after one batch for a box,
    and after two for components, whose first accepted batch defines the regions to compare.
    The first consolidation batch is pure, so the purity test stops consolidation. Leanness is
    off, so no region shrinks.

    Regression: the consolidation stop clears the exploration convergence fact.
    """
    result = (
        optimize_components(
            _all_good,
            _CENTER_BOX,
            _UNIT_SPACE,
            _TWO_COMPONENTS,
            options=ComponentSsoOptions(
                number_samples=10,
                maximum_exploration_iterations=3,
                maximum_consolidation_iterations=3,
                fixed_exploration_iterations=False,
                fixed_consolidation_iterations=False,
                growth_rate=0.0,
                adaptive_growth=False,
                apply_leanness=LeannessPolicy.NEVER,
            ),
            rng=0,
        )
        if component
        else optimize_box(
            _all_good,
            _CENTER_BOX,
            _UNIT_SPACE,
            options=BoxSsoOptions(
                number_samples=10,
                maximum_exploration_iterations=3,
                maximum_consolidation_iterations=3,
                fixed_exploration_iterations=False,
                fixed_consolidation_iterations=False,
                growth_rate=0.0,
                adaptive_growth=False,
                apply_leanness=LeannessPolicy.NEVER,
            ),
            rng=0,
        )
    )
    summary = result.operation_summary
    assert summary is not None
    assert summary.exploration_iterations == (2 if component else 1)
    assert summary.consolidation_iterations == 1
    assert summary.converged_exploration
    assert summary.converged_consolidation
    assert result.termination_reason is SsoTerminationReason.CONSOLIDATION_COMPLETE


@dataclass(frozen=True, slots=True, eq=False)
class _UnavailableProposalRegion(PlanarRegion):
    """Planar region whose every trimming proposal has unavailable arithmetic."""

    def propose_trimming(self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike) -> Never:
        """Raise the unavailable-geometry error of a failed proposal.

        Parameters
        ----------
        samples : array-like
            Local designs of the trimming input; not read.
        remove_index : int
            Zero-based row that the proposal would remove; not read.
        is_keep : array-like
            Boolean mask of the rows to keep; not read.

        Returns
        -------
        Never
            Never returns.

        Raises
        ------
        GeometryUnavailableError
            Always, with the status ``arithmetic-unavailable``.
        """
        del samples, remove_index, is_keep
        raise GeometryUnavailableError("controlled proposal", status="arithmetic-unavailable")


@pytest.mark.parametrize(("maximum_passes", "stopped_at_cap"), [(2, False), (1, True)])
def test_operation_summary_separates_unavailable_geometry_from_the_pass_cap(
    maximum_passes: int, stopped_at_cap: bool
) -> None:
    """Only a pass cap that refused a requested pass marks the trimming search incomplete.

    Parameters
    ----------
    maximum_passes : int
        ``maximum_trimming_passes`` of the run.
    stopped_at_cap : bool
        Whether the cap refuses a requested pass, and so the expected summary flag.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Rows with ``x1 > 0.55`` are bad, so the batch has rows to trim. Every proposal of both
    components raises unavailable arithmetic, so every trimming search is incomplete and keeps
    its regions. Single passes over the two default removal orders request two passes. A cap of
    2 refuses no pass: the search is incomplete only because of unavailable geometry, although
    it completed exactly ``maximum_trimming_passes`` passes. A cap of 1 refuses the second pass.

    Regression: a search that used exactly the allowed passes is reported as stopped at the cap.
    """

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficit ``x1 - 0.55`` without physical deficits.

        Parameters
        ----------
        samples : FloatArray, shape (n_samples, 2)
            Finite designs, one per row.

        Returns
        -------
        DesignEvaluation
            One performance deficit per row and an empty physical matrix.
        """
        return DesignEvaluation(samples[:, :1] - 0.55, np.empty((len(samples), 0)))

    result = optimize_components(
        evaluator,
        tuple(_UnavailableProposalRegion(Box([0.4], [0.6])) for _ in range(2)),
        _UNIT_SPACE,
        _TWO_COMPONENTS,
        options=ComponentSsoOptions(
            number_samples=10,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            trimming_passes=TrimmingPasses.SINGLE,
            maximum_trimming_passes=maximum_passes,
            apply_leanness=LeannessPolicy.NEVER,
        ),
        rng=0,
    )
    record = result.iterations[0]
    assert record.trimming_search_complete is False
    assert record.trimming_passes_completed == maximum_passes
    assert {item.status for item in record.trimming_geometry_evidence} == {"arithmetic-unavailable"}
    summary = result.operation_summary
    assert summary is not None
    assert summary.trimming_search_incomplete is stopped_at_cap


@pytest.mark.parametrize("component", [False, True], ids=["box", "component"])
def test_finalization_timings_separate_final_leanness(component: bool) -> None:
    """Final leanness has its own time inside the final processing time of the run.

    Parameters
    ----------
    component : bool
        Whether the run is a component run with two one-variable components.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The disk fixture accepts its first batch, so a run with ``apply_leanness="always"`` has
    evidence for final leanness. The final processing contains the final leanness, and the run
    contains every iteration and the final processing, so the three times are ordered. With
    ``"never"``, no final leanness runs, so its time is unavailable, not zero.

    Regression: final leanness time hides inside an untimed tail of the run.
    """
    for policy in ("always", "never"):
        result = (
            optimize_components(
                _disk,
                _INITIAL_BOX,
                _DESIGN_SPACE,
                _TWO_COMPONENTS,
                options=ComponentSsoOptions(
                    maximum_exploration_iterations=2,
                    maximum_consolidation_iterations=2,
                    number_samples=20,
                    apply_leanness=LeannessPolicy(policy),
                ),
                rng=1,
            )
            if component
            else optimize_box(
                _disk,
                _INITIAL_BOX,
                _DESIGN_SPACE,
                options=BoxSsoOptions(
                    maximum_exploration_iterations=2,
                    maximum_consolidation_iterations=2,
                    number_samples=20,
                    apply_leanness=LeannessPolicy(policy),
                ),
                rng=1,
            )
        )
        timings = result.finalization_timings
        assert timings is not None and result.elapsed_seconds is not None
        if policy == "always":
            assert timings.leanness is not None
            assert 0.0 <= timings.leanness <= timings.total
        else:
            assert timings.leanness is None
        assert result.elapsed_seconds >= timings.total
        assert result.elapsed_seconds >= sum(record.timings.total for record in result.iterations)
