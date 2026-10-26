"""Test result signals that the box and component SSO workflows share.

Each test runs both workflows with the same controlled samples and deficits. Both workflows must
apply the same scoring, budget, retention, growth, and trimming rules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import partial
from typing import Never

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from designopt.core import DeficitScoringPolicy, DesignEvaluation, RequirementSpace
from designopt.core.arrays import BoolArray, FloatArray, IntArray
from designopt.core.geometry import Box
from designopt.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    BoxTrimmingControls,
    BoxTrimResult,
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    ComponentTrimmingControls,
    ComponentTrimResult,
    LeannessPolicy,
    MappingEvaluator,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    OptimizationPhase,
    PlanarRegion,
    SamplingControls,
    SamplingResult,
    TrimmingPasses,
    optimize_box,
    optimize_components,
    trim_box,
    trim_components,
)
from designopt.sso.models import (
    BoxTrimmingStrategy,
    ComponentTrimmingStrategy,
    SsoIterationRecord,
    SsoTerminationReason,
)


def _constant(samples: FloatArray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance column filled with -1 and a physical matrix of shape (n,
        0).

    Notes
    -----
    The deficit is -1 for one performance requirement and the physical matrix has zero columns.
    Every input row is acceptable.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _fixed_candidate_sampler(points: FloatArray) -> Callable[..., SamplingResult]:
    """Return a candidate sampler that supplies the same controlled rows on every call.

    Parameters
    ----------
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    callable
        Sampling callback with the controlled row-generation behavior described above.

    Notes
    -----
    The returned closure retains the supplied matrix and ignores changing candidates. Callers
    use it only when those rows lie inside every requested candidate.
    """

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the controlled rows and no padding.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Candidate component regions in layout order. Ignored by this controlled callback.
        layout : ComponentLayout
            Component-to-global coordinate mapping and complete design dimension. Ignored by
            this controlled callback.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        controls : SamplingControls
            Typed work and retention controls supplied at the callback boundary. Ignored by this
            controlled callback.

        Returns
        -------
        SamplingResult
            Controlled sample rows, padding rows, proposal count, and batch count. No model
            evaluations occur here.
        """
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


def _good(points: FloatArray) -> DesignEvaluation:
    """Return strictly good, physically feasible labels for every controlled row.

    Parameters
    ----------
    points : ndarray of float
        Controlled design rows in global coordinate order.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance and one physical column, both filled with -1 for every
        input row.

    Notes
    -----
    Both requirement groups receive -1, so every row is jointly acceptable and useful.
    """
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_sampler(points: ArrayLike) -> Callable[[Box, int, np.random.Generator], FloatArray]:
    """Create a box sampler for a controlled example with literal values.

    Parameters
    ----------
    points : array-like
        Controlled design rows in global coordinate order.

    Returns
    -------
    callable
        Sampling callback with the controlled row-generation behavior described above.

    Notes
    -----
    The closure returns a fresh float array copy each time. It is used only where the literal
    rows match the requested sample count and box.
    """
    values = np.asarray(points, dtype=float)
    return lambda box, count, rng: values.copy()


@pytest.mark.parametrize("component", [False, True])
def test_workflow_retained_scores_use_the_same_scoring_policy(component: bool) -> None:
    """Both geometry workflows retain the configured ranking and deficit labels.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Maximum bad-deficit aggregation ranks [4, 0], [3, 3], and [-1, -1] as 4, 3, and -1.

    Regression: Retain scores from the configured policy in both optimizer families.
    """
    points = np.array([[0.2], [0.5], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return controlled deficits whose ranking is known by inspection.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Fixed three-row performance matrix [[4, 0], [3, 3], [-1, -1]] and no physical
            columns. The controlled input must have three rows.

        Notes
        -----
        Maximum bad-deficit aggregation ranks [4, 0], [3, 3], and [-1, -1] as 4, 3, and -1.
        """
        return DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((len(samples), 0)))

    common = dict(
        number_samples=3,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        save_design_score=True,
        save_is_good_performance=True,
        apply_leanness=LeannessPolicy.NEVER,
        adaptive_growth=False,
        performance_scoring=DeficitScoringPolicy(score_bad="max"),
    )
    domain = Box([0], [1])
    if component:
        result = optimize_components(
            evaluator,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                candidate_sampler=_fixed_candidate_sampler(points),
                use_shape_samples_exploration=False,
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            domain,
            domain,
            options=BoxSsoOptions(**common, sampler=lambda box, count, rng: points),
        )
    record = result.iterations[0]
    np.testing.assert_allclose(record.design_score, [4, 3, -1], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(record.is_good_performance, [False, False, True])


_RETENTION_EXPECTATIONS = [
    ({}, set()),
    ({"save_evaluated_samples": True}, {"evaluated_samples"}),
    ({"save_design_score": True}, {"design_score"}),
    ({"save_is_good_performance": True}, {"is_good_performance"}),
    ({"save_is_physically_feasible": True}, {"is_physically_feasible"}),
    ({"save_is_acceptable": True}, {"is_acceptable"}),
    ({"save_is_useful": True}, {"is_useful"}),
    ({"save_evaluation_output": True}, {"evaluation_output"}),
    ({"save_evaluation": True}, {"evaluation", "evaluation_output"}),
]


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize(("flags", "retained"), _RETENTION_EXPECTATIONS)
def test_retention_flags_select_only_requested_observations(
    component: bool, flags: dict[str, bool], retained: set[str]
) -> None:
    """Each retention control keeps its requested observation and leaves the others None.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    flags : dict
        Retention options enabled for this case; omitted options remain disabled.
    retained : set[str]
        Exact record-field names that this case must retain.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rows 0.2 and 0.8 have performance deficits -0.3 and 0.3 against the limit 0.5.

    Regression: Retention flags dropping requested observations or populating unrequested fields.
    """
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return controlled deficits and evaluator metadata.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix samples - 0.5, no physical columns, and metadata
            cost [2, 3] for the controlled two-row batch.

        Notes
        -----
        Independent fields stay None unless requested; retaining the evaluation also retains its
        output metadata.
        """
        return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)), {"cost": [2, 3]})

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
        **flags,
    )
    domain = Box([0], [1])
    if component:
        result = optimize_components(
            evaluator,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                candidate_sampler=_fixed_candidate_sampler(points),
                use_padding=False,
                use_shape_samples_exploration=False,
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            domain,
            domain,
            options=BoxSsoOptions(**common, sampler=lambda box, count, rng: points),
        )
    record = result.iterations[0]
    expected = {
        "evaluated_samples": points,
        "design_score": [-0.3, 0.3],
        "is_good_performance": [True, False],
        "is_physically_feasible": [True, True],
        "is_acceptable": [True, False],
        "is_useful": [True, True],
    }
    for name in (
        "evaluated_samples",
        "evaluation",
        "evaluation_output",
        "design_score",
        "is_good_performance",
        "is_physically_feasible",
        "is_acceptable",
        "is_useful",
    ):
        value = getattr(record, name)
        if name not in retained:
            assert value is None
        elif name == "evaluation":
            np.testing.assert_allclose(value.performance_deficit, [[-0.3], [0.3]], atol=1e-12)
        elif name == "evaluation_output":
            np.testing.assert_array_equal(value["cost"], [2, 3])
        elif name in {"evaluated_samples", "design_score"}:
            np.testing.assert_allclose(value, expected[name], atol=1e-12)
        else:
            np.testing.assert_array_equal(value, expected[name])


def test_iteration_record_snapshots_retained_observations() -> None:
    """A record owns read-only copies, so caller changes cannot rewrite retained samples.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The record copies and freezes numerical observations at construction time.

    Regression: Prevent caller edits from rewriting stored iteration samples or scores.
    """
    samples = np.array([[0.2], [0.8]])
    score = np.array([-0.1, 0.3])
    record = SsoIterationRecord(
        phase=OptimizationPhase.CONSOLIDATION,
        growth_rate=0.1,
        number_evaluated_samples=2,
        number_good_designs=1,
        number_physically_feasible_designs=2,
        number_acceptable_and_useful_designs=1,
        number_acceptable_designs=1,
        number_useful_designs=2,
        measure_before_trim=2.0,
        measure_after_trim=1.0,
        purity=0.5,
        evaluated_samples=samples,
        design_score=score,
    )
    samples[:] = 9
    score[:] = 9
    np.testing.assert_allclose(record.evaluated_samples, [[0.2], [0.8]], atol=1e-12)
    np.testing.assert_allclose(record.design_score, [-0.1, 0.3], atol=1e-12)
    assert not record.evaluated_samples.flags.writeable
    assert not record.design_score.flags.writeable


def _capped_trim_run(
    component: bool, trimmer: BoxTrimmingStrategy | ComponentTrimmingStrategy
) -> BoxOptimizationResult | ComponentOptimizationResult:
    """Run one exploration iteration with a one-pass cap and a controlled kept/excluded pair.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    trimmer : callable
        Box or component trimming callback supplied to the matching workflow.

    Returns
    -------
    BoxOptimizationResult | ComponentOptimizationResult
        Run one exploration iteration with a one-pass cap and a controlled kept/excluded pair.

    Notes
    -----
    The controlled rows 0.2 and 0.8 straddle the limit 0.5. One full-search pass cannot complete
    the anchor search.
    """
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Classify the lower point good and the upper point bad.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix samples - 0.5 and physical shape (n, 0).
        """
        return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)))

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        maximum_trimming_passes=1,
        trimming_passes="full",
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    domain = Box([0], [1])
    if component:
        options = ComponentSsoOptions(
            **common,
            candidate_sampler=_fixed_candidate_sampler(points),
            use_shape_samples_exploration=False,
            trimmer=trimmer,
        )
        return optimize_components(
            evaluator,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=options,
            rng=np.random.default_rng(3),
        )
    return optimize_box(
        evaluator,
        domain,
        domain,
        options=BoxSsoOptions(**common, sampler=lambda box, count, rng: points, trimmer=trimmer),
        rng=np.random.default_rng(3),
    )


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("wrapper", ["partial", "lambda"])
def test_wrapped_builtin_trimmer_gives_the_plain_capped_result(
    component: bool, wrapper: str
) -> None:
    """Wrapping a built-in trimmer cannot waive or change the workflow pass cap.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    wrapper : str
        Trimmer binding form: partial or lambda.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The controls record governs plain, partial, and lambda calls regardless of callback
    identity.

    Regression: Prevent trimmer wrappers from waiving a workflow's search-pass cap.
    """
    builtin: Callable[..., object] = trim_components if component else trim_box
    wrapped: Callable[..., object] = (
        partial(builtin, passes=TrimmingPasses.FULL)
        if wrapper == "partial"
        else lambda *args, **kwargs: builtin(*args, **kwargs)
    )
    plain = _capped_trim_run(component, builtin)
    result = _capped_trim_run(component, wrapped)
    # The one-pass cap stops the full anchor search before it is complete.
    assert plain.iterations[0].trimming_passes_completed <= 1
    assert plain.iterations[0].trimming_search_complete is False
    assert plain.termination_reason is SsoTerminationReason.WORK_LIMIT
    assert (
        result.iterations[0].trimming_passes_completed
        == plain.iterations[0].trimming_passes_completed
    )
    assert (
        result.iterations[0].trimming_search_complete
        == plain.iterations[0].trimming_search_complete
    )
    assert result.termination_reason is plain.termination_reason
    queries = np.array([[0.1], [0.3], [0.5], [0.7], [0.9]])
    if component:
        np.testing.assert_array_equal(
            result.candidate_regions[0].classify(queries).is_inside,
            plain.candidate_regions[0].classify(queries).is_inside,
        )
    else:
        np.testing.assert_allclose(
            result.candidate_box.as_array(), plain.candidate_box.as_array(), atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("component", [False, True])
def test_custom_trimmer_receives_the_configured_controls(component: bool) -> None:
    """A custom trimmer receives the configured pass cap and retention choice.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The extension boundary forwards the same typed control record used by the built-in trimmer.

    Regression: Custom trimmers losing configured pass limits or diagnostic-retention controls.
    """
    received: list[object] = []
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Classify the lower point good and the upper point bad.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix samples - 0.5 and physical shape (n, 0).

        Notes
        -----
        The extension boundary forwards the same typed control record used by the built-in
        trimmer.
        """
        return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)))

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        maximum_trimming_passes=3,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    domain = Box([0], [1])
    if component:

        def component_trimmer(
            *args: object, controls: ComponentTrimmingControls, **kwargs: object
        ) -> ComponentTrimResult:
            """Record the received controls and delegate to the built-in trimmer.

            Parameters
            ----------
            controls : ComponentTrimmingControls
                Typed work and retention controls supplied at the callback boundary.
            *args : object
                Remaining positional arguments of the wrapped callback interface.
            **kwargs : object
                Additional keyword options forwarded by the workflow.

            Returns
            -------
            ComponentTrimResult
                Component regions, their measures, and selected cut descriptions, with only the
                work facts explicitly supplied by this callback.

            Notes
            -----
            The extension boundary forwards the same typed control record used by the built-in
            trimmer.
            """
            received.append(controls)
            return trim_components(*args, controls=controls, **kwargs)

        optimize_components(
            evaluator,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                candidate_sampler=_fixed_candidate_sampler(points),
                use_shape_samples_exploration=False,
                save_trimming_diagnostics=True,
                trimmer=component_trimmer,
            ),
        )
        expected: object = ComponentTrimmingControls(maximum_passes=3, retain_diagnostics=True)
    else:

        def box_trimmer(
            *args: object, controls: BoxTrimmingControls, **kwargs: object
        ) -> BoxTrimResult:
            """Record the received controls and delegate to the built-in trimmer.

            Parameters
            ----------
            controls : BoxTrimmingControls
                Typed work and retention controls supplied at the callback boundary.
            *args : object
                Remaining positional arguments of the wrapped callback interface.
            **kwargs : object
                Additional keyword options forwarded by the workflow.

            Returns
            -------
            BoxTrimResult
                Record the received controls and delegate to the built-in trimmer.

            Notes
            -----
            The extension boundary forwards the same typed control record used by the built-in
            trimmer.
            """
            received.append(controls)
            return trim_box(*args, controls=controls, **kwargs)

        optimize_box(
            evaluator,
            domain,
            domain,
            options=BoxSsoOptions(
                **common, sampler=lambda box, count, rng: points, trimmer=box_trimmer
            ),
        )
        expected = BoxTrimmingControls(maximum_passes=3)
    assert received
    assert all(item == expected for item in received)


@pytest.mark.parametrize("component", [False, True])
def test_workflow_model_budget_spans_iterations_and_keeps_compact_work(component: bool) -> None:
    """A run returns its retained geometry and actual-work summary at the model cap.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One admitted row exhausts the run budget and leaves actual-work diagnostics with retained
    geometry.

    Regression: Prevent each iteration from restarting the optimizer's total model-row allowance.
    """
    common = dict(
        number_samples=1,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=0,
        model_work=ModelWorkPolicy(1),
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    domain = Box([0], [1])
    if component:
        result = optimize_components(
            _constant,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(**common, use_shape_samples_exploration=False),
        )
    else:
        result = optimize_box(_constant, domain, domain, options=BoxSsoOptions(**common))
    assert result.model_work.total_rows == 1
    assert sum(item.number_evaluated_samples for item in result.iterations) == 1
    assert result.termination_reason is SsoTerminationReason.WORK_LIMIT


def _useful_below(samples: FloatArray) -> DesignEvaluation:
    """Accept every row; rows with x0 above 0.6 are physically infeasible, so not useful.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with performance column -1 and physical column x0 - 0.6 for every input row.

    Notes
    -----
    Performance is always satisfied, but physical deficit x0 - 0.6 rejects the upper part of the
    unit interval.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), samples[:, :1] - 0.6)


def _end_only_run(component: bool, iterations: int, model_work: ModelWorkPolicy) -> Box:
    """Run an END_ONLY consolidation search on [0, 1] and return the box of its result.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    iterations : int
        Requested nonnegative consolidation-iteration limit; exploration is disabled.
    model_work : ModelWorkPolicy
        Model-row policy that caps the complete controlled optimization run.

    Returns
    -------
    Box
        Run an END_ONLY consolidation search on [0, 1] and return the box of its result.

    Notes
    -----
    The final box includes requested end-only leanness even when the model-work policy ends the
    run before its iteration limit.
    """
    common = dict(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=iterations,
        number_samples=8,
        apply_leanness=LeannessPolicy.END_ONLY,
        model_work=model_work,
    )
    domain = Box([0.0], [1.0])
    if component:
        result = optimize_components(
            _useful_below,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(**common, use_padding=False),
            rng=3,
        )
        return result.candidate_regions[0].sampling_box
    return optimize_box(
        _useful_below, domain, domain, options=BoxSsoOptions(**common), rng=3
    ).candidate_box


@pytest.mark.parametrize("component", [False, True])
def test_end_only_leanness_applies_after_a_model_work_stop(component: bool) -> None:
    """A run stopped by its model-row cap still removes geometry that no useful row supports.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cap of 8 rows admits one 8-row consolidation iteration, then stops the run with
    work-limit. The final leanness must then give the geometry of an uncapped run with that one
    completed iteration. Without leanness, the box would keep its infeasible part above x0 =
    0.6.

    Regression: Prevent model-budget termination from skipping requested final leanness.
    """
    capped = _end_only_run(component, 3, ModelWorkPolicy(8))
    uncapped = _end_only_run(component, 1, ModelWorkPolicy())
    np.testing.assert_allclose(capped.as_array(), uncapped.as_array(), rtol=0, atol=1e-12)
    assert capped.upper[0] < 1.0


def test_evaluator_model_work_cap_limits_each_call_inside_a_run() -> None:
    """An evaluator cap of 8 rows limits each 4-row call, not the 12-row run.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each call reports its own 4 rows, and the run reports all 12 rows. No cap stops the run, and
    its last consolidation batch is pure, so it reports ``consolidation-complete``.

    Regression: An evaluator's per-call cap incorrectly limiting cumulative optimizer work.
    """
    evaluator = MultiFidelityEvaluator(
        _constant,
        _constant,
        lambda samples, evaluation: np.zeros(len(samples), dtype=bool),
        model_work=ModelWorkPolicy(8),
    )
    domain = Box([0.0], [1.0])
    result = optimize_box(
        evaluator,
        domain,
        domain,
        options=BoxSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            number_samples=4,
            save_evaluation_output=True,
        ),
        rng=1,
    )
    assert result.termination_reasons == (SsoTerminationReason.CONSOLIDATION_COMPLETE,)
    assert result.model_work.total_rows == 12
    assert [record.evaluation_output.model_work.total_rows for record in result.iterations] == [
        4,
        4,
        4,
    ]


def test_nested_optimizer_keeps_its_own_cap_and_counts_in_the_enclosing_call() -> None:
    """A capped run inside an evaluator call stops at its own cap and reports its own rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The inner run allows 4 model rows: two 2-row consolidation iterations, then work-limit. The
    last evaluated batch is pure, so the inner status is ``consolidation-complete`` with
    ``work-limit`` second. The enclosing multifidelity call counts the same 4 rows in its own
    summary.

    Regression: Prevent nested optimization from sharing the wrong cap or hiding inner model work.
    """
    inner_results = []

    class InnerRunEvaluator:
        """Run one capped box optimization for each call; return satisfied deficits."""

        model_work_is_composite = True

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Run the inner optimizer, then report every row as satisfied.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance column -1 and no physical columns, after the inner
                capped optimization completes.

            Notes
            -----
            The inner run owns its four-row limit; the enclosing composite evaluation also
            accounts for those four rows.
            """
            domain = Box([0.0], [1.0])
            inner_results.append(
                optimize_box(
                    _constant,
                    domain,
                    domain,
                    options=BoxSsoOptions(
                        maximum_exploration_iterations=0,
                        maximum_consolidation_iterations=3,
                        number_samples=2,
                        model_work=ModelWorkPolicy(4),
                    ),
                    rng=1,
                )
            )
            return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    output = MultiFidelityEvaluator(
        InnerRunEvaluator(),
        _constant,
        lambda samples, evaluation: np.zeros(len(samples), dtype=bool),
    ).evaluate(np.zeros((1, 1)))
    (inner,) = inner_results
    assert inner.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.WORK_LIMIT,
    )
    assert inner.model_work.total_rows == 4
    assert len(inner.iterations) == 2
    assert output.metadata.model_work.total_rows == 4


@pytest.mark.parametrize("component", [False, True])
def test_total_and_phase_budgets_count_actual_evaluated_rows(component: bool) -> None:
    """Explicit iteration limits cannot override total or additional phase caps.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The exploration cap of 3 rows refuses the second exploration batch. Consolidation then runs
    two pure batches until the total cap of 9 and the consolidation cap of 6 refuse the third.
    Every triggered reason stays in ``termination_reasons``, in the SsoTerminationReason priority.
    The exploration cap does not name a run with a consolidation phase.

    Regression: Prevent explicit iteration limits from overriding total or phase evaluation budgets.
    """
    evaluated_rows = 0

    def counting(points: FloatArray) -> DesignEvaluation:
        """Count actual model rows independently of optimizer diagnostics.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order.

        Returns
        -------
        DesignEvaluation
            Evaluation with one performance and one physical column, both filled with -1, after
            counting the actual input rows.

        Notes
        -----
        Complete batches are admitted only when every relevant remaining row allowance can fund
        them.
        """
        nonlocal evaluated_rows
        evaluated_rows += len(points)
        return _good(points)

    kwargs = dict(
        number_samples=3,
        maximum_exploration_iterations=4,
        maximum_consolidation_iterations=4,
        maximum_function_evaluations=9,
        maximum_exploration_evaluations=3,
        maximum_consolidation_evaluations=6,
        apply_leanness=LeannessPolicy.NEVER,
    )
    if component:
        result = optimize_components(
            counting,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **kwargs, use_shape_samples_exploration=False, use_shape_samples_consolidation=False
            ),
            rng=2,
        )
    else:
        result = optimize_box(
            counting, Box([0], [1]), Box([0], [1]), options=BoxSsoOptions(**kwargs), rng=2
        )
    assert evaluated_rows == 9
    assert sum(item.number_evaluated_samples for item in result.iterations) == 9
    assert (
        sum(
            item.number_evaluated_samples
            for item in result.iterations
            if item.phase.value == "exploration"
        )
        == 3
    )
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.EVALUATION_LIMIT,
        SsoTerminationReason.CONSOLIDATION_EVALUATION_LIMIT,
    )


@pytest.mark.parametrize("component", [False, True])
def test_adaptation_uses_the_actual_pre_growth_measure(component: bool) -> None:
    """The .04 to .16 growth and .09 trim controlled test example yields rate .120742.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Growth from 0.04 to 0.16 and trim to 0.09 supply distinct evidence for the volume adaptation
    formula.

    Regression: Growth adaptation using the trimmed measure as the previous geometric volume.
    """
    points = np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    domain, initial, trimmed = (
        Box([0, 0], [1, 1]),
        Box([0.4, 0.4], [0.6, 0.6]),
        Box([0.35, 0.35], [0.65, 0.65]),
    )

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Return the controlled purity .75 and usefulness one.

        Parameters
        ----------
        values : ndarray of float
            Controlled numeric values supplied by the selected case. Ignored by this controlled
            callback.

        Returns
        -------
        DesignEvaluation
            Fixed four-row performance column [-1, -1, -1, 1] and physical column -1, giving
            purity 0.75 and usefulness one.

        Notes
        -----
        Growth from 0.04 to 0.16 and trim to 0.09 supply distinct evidence for the volume
        adaptation formula.
        """
        return DesignEvaluation(np.array([[-1], [-1], [-1], [1]]), -np.ones((4, 1)))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Keep the controlled .09 geometric measure after each trim.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        viable : ndarray of bool
            Boolean mask of evaluated rows that the selected requirement space protects. Ignored
            by this controlled callback.
        order : ndarray of int
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        candidate : Box | Sequence[CandidateRegion]
            Current box or component-region sequence supplied at the trimming callback boundary.
            Ignored by this controlled callback.
        *args : object
            Remaining positional arguments of the wrapped callback interface. Ignored by this
            controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult | tuple[Box, float]
            Keep the controlled .09 geometric measure after each trim.

        Notes
        -----
        Growth from 0.04 to 0.16 and trim to 0.09 supply distinct evidence for the volume
        adaptation formula.
        """
        if component:
            return ComponentTrimResult(
                (PlanarRegion(domain, sampling_bounds=trimmed),), np.array([0.09]), (None,)
            )
        return trimmed, 0.09

    common = dict(
        number_samples=4,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=0,
        trimmer=trimmer,
        growth_rate=0.1,
        apply_leanness=LeannessPolicy.NEVER,
    )
    if component:
        result = optimize_components(
            evaluator,
            initial,
            domain,
            ComponentLayout(([0, 1],), 2),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_exploration=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 2)), count, 1
                ),
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            initial,
            domain,
            options=BoxSsoOptions(**common, sampler=_fixed_sampler(points)),
        )
    assert result.iterations[1].growth_rate == pytest.approx(0.120742, abs=1e-6)


@pytest.mark.parametrize("component", [False, True])
def test_trimmed_iteration_times_order_trim_and_leanness_apart(component: bool) -> None:
    """A trimmed iteration reports the removal order, the trim, and the leanness pass apart.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Box and component SSO use the same stage names, so their times are comparable. The stage
    times never overlap, so their sum fits in the iteration total.

    Regression: Timing records merging trimming stages or counting overlapping time twice.
    """

    def disk(samples: FloatArray) -> DesignEvaluation:
        """Accept the designs inside the disk of radius sqrt(0.5).

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) containing sum(samples**2) - 0.5 and
            physical shape (n, 0).

        Notes
        -----
        Nonoverlapping stage durations must fit inside the total elapsed iteration time.
        """
        return DesignEvaluation(
            np.sum(samples**2, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
        )

    domain, initial = Box([-1, -1], [1, 1]), Box([-0.6, -0.6], [0.6, 0.6])
    common = dict(
        number_samples=60,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.ALWAYS,
    )
    if component:
        result = optimize_components(
            disk,
            initial,
            domain,
            ComponentLayout(([0, 1],), 2),
            options=ComponentSsoOptions(**common),
            rng=np.random.default_rng(3),
        )
    else:
        result = optimize_box(
            disk, initial, domain, options=BoxSsoOptions(**common), rng=np.random.default_rng(3)
        )
    timings = result.iterations[0].timings
    assert timings.trimming_order > 0.0
    assert timings.trim > 0.0
    assert timings.leanness > 0.0
    stages = (
        timings.adapt_growth_rate
        + timings.grow
        + timings.generate
        + timings.evaluate
        + timings.label
        + timings.count
        + timings.shape
        + timings.prepare
        + timings.trimming_order
        + timings.trim
        + timings.leanness
        + timings.measure
        + timings.convergence
    )
    assert stages <= timings.total


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_no_trim_consolidation_uses_latest_useful_evidence(
    component: bool, policy: LeannessPolicy
) -> None:
    """Latest accepted evidence retains .7/.9 and removes useless .1/.2.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    policy : LeannessPolicy
        Per-iteration or end-only leanness policy selected by the case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All rows have acceptable performance, but only 0.7 and 0.9 satisfy physical usefulness.

    Regression: A consolidation purity shortcut losing current evidence for final leanness.
    """
    points = np.array([[0.1], [0.2], [0.7], [0.9]])

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Separate acceptability from usefulness on the controlled rows.

        Parameters
        ----------
        values : ndarray of float
            Controlled numeric values supplied by the selected case.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix -1 and physical matrix 0.6 - values, both with
            the input shape (n, d).

        Notes
        -----
        All rows have acceptable performance, but only 0.7 and 0.9 satisfy physical usefulness.
        """
        return DesignEvaluation(-np.ones_like(values), 0.6 - values)

    common = dict(
        number_samples=4,
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=1,
        apply_leanness=policy,
    )
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 1)), count, 1
                ),
                use_shape_samples_consolidation=False,
            ),
        )
        inside = result.candidate_regions[0].classify(points).is_inside
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=_fixed_sampler(points)),
        )
        inside = result.candidate_box.classify(points)[0]
    np.testing.assert_array_equal(inside, [False, False, True, True])


@pytest.mark.parametrize("component", [False, True])
def test_rejected_growth_cannot_replace_retained_leanness_evidence(component: bool) -> None:
    """Final leanness uses the accepted candidate after a later growth rollback.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A later rejected batch cannot authorize cuts against the earlier retained region.

    Regression: Keep accepted leanness evidence after a later growth rollback.
    """

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return box endpoints after wider growth and repeated midpoints for the earlier accepted
        box.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Two-row endpoint matrix when box.lower[0] < 0.25; otherwise the literal
            one-coordinate midpoint rows [[0.5], [0.5]].

        Notes
        -----
        A later rejected batch cannot authorize cuts against the earlier retained region.
        """
        return box.as_array().copy() if box.lower[0] < 0.25 else np.array([[0.5], [0.5]])

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Only the retained midpoint meets the performance requirement.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix abs(points - 0.5) - 0.05 and physical matrix -1,
            both with the input shape (n, d).

        Notes
        -----
        A later rejected batch cannot authorize cuts against the earlier retained region.
        """
        return DesignEvaluation(np.abs(points - 0.5) - 0.05, -np.ones_like(points))

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=0,
        apply_leanness=LeannessPolicy.END_ONLY,
        growth_rate=0.1,
        adaptive_growth=False,
    )
    if component:
        result = optimize_components(
            evaluator,
            Box([0.4], [0.6]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    sampler(regions[0].sampling_box, count, rng), np.empty((0, 1)), count, 1
                ),
                use_shape_samples_exploration=False,
            ),
        )
        box = result.candidate_regions[0].sampling_box
    else:
        result = optimize_box(
            evaluator,
            Box([0.4], [0.6]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=sampler),
        )
        box = result.candidate_box
    np.testing.assert_allclose(box.as_array(), [[0.3], [0.7]], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_partial_trim_search_records_honest_iteration_evidence(component: bool) -> None:
    """A one-pass full-search cap does not claim exhaustive convergence.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Removing the observed rejection does not establish that every configured anchor/order pass
    was searched.

    Regression: Prevent a one-pass bounded search from claiming exhaustive convergence.
    """
    points = np.array([[0.2], [0.8]])

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """The upper row is excluded, while the lower row is jointly viable.

        Parameters
        ----------
        values : ndarray of float
            Controlled numeric values supplied by the selected case.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix values - 0.5 and physical matrix -1, both with
            the input shape (n, d).

        Notes
        -----
        Removing the observed rejection does not establish that every configured anchor/order
        pass was searched.
        """
        return DesignEvaluation(values - 0.5, -np.ones_like(values))

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        maximum_trimming_passes=1,
        trimming_passes="full",
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_exploration=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 1)), count, 1
                ),
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=_fixed_sampler(points)),
        )
    assert result.termination_reason.value == "work-limit"
    assert result.iterations[0].trimming_search_complete is False
    assert result.iterations[0].trimming_passes_completed == 1
    assert result.iterations[0].residual_exclusions == 0
    if component:
        assert result.iterations[0].trimming_timings is not None


@pytest.mark.parametrize("component", [False, True])
def test_custom_trim_unknown_work_facts_remain_unavailable(component: bool) -> None:
    """A configured function can return geometry without falsely reporting a completed search.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The workflow can compute residual membership but cannot infer unreported pass counts or
    search completeness.

    Regression: Prevent omitted custom-trimmer work facts from being fabricated as completed search.
    """

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """The upper evaluated row is a requested exclusion.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance matrix points - 0.5 and physical matrix -1, both with
            the input shape (n, d).

        Notes
        -----
        The workflow can compute residual membership but cannot infer unreported pass counts or
        search completeness.
        """
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Return the candidate unchanged, with search work facts omitted.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        viable : ndarray of bool
            Boolean mask of evaluated rows that the selected requirement space protects. Ignored
            by this controlled callback.
        order : ndarray of int
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column. Ignored by this controlled callback.
        candidate : Box | Sequence[CandidateRegion]
            Current box or component-region sequence supplied at the trimming callback boundary.
        *args : object
            Remaining positional arguments of the wrapped callback interface. Ignored by this
            controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult | tuple[Box, float]
            The candidate unchanged, with search work facts omitted.

        Notes
        -----
        The workflow can compute residual membership but cannot infer unreported pass counts or
        search completeness.
        """
        if component:
            return ComponentTrimResult(tuple(candidate), np.array([1.0]), (None,))
        return candidate, 1.0

    common = dict(
        number_samples=2,
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=1,
        trimmer=trimmer,
        apply_leanness=LeannessPolicy.NEVER,
    )
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_consolidation=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    np.array([[0.2], [0.8]]), np.empty((0, 1)), count, 1
                ),
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=_fixed_sampler([[0.2], [0.8]])),
        )
    assert result.iterations[0].trimming_search_complete is None
    assert result.iterations[0].trimming_passes_completed is None
    assert result.iterations[0].residual_exclusions == 1
    if component:
        assert result.iterations[0].trimming_timings is None
    assert result.termination_reason.value == "iteration-limit"


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("consolidation", [False, True])
@pytest.mark.parametrize(
    "space,expected,excluded",
    [
        (RequirementSpace.OMEGA_0, [True, True, False, False], {2, 3}),
        (RequirementSpace.OMEGA_1, [True, False, False, False], {1, 2, 3}),
        (RequirementSpace.OMEGA_2, [True, False, False, False], {2, 3}),
        (RequirementSpace.OMEGA_3, [True, False, False, False], {2}),
    ],
)
def test_both_optimizer_callbacks_receive_joint_anchors_and_distinct_exclusions(
    component: bool,
    consolidation: bool,
    space: RequirementSpace,
    expected: list[bool],
    excluded: set[int],
) -> None:
    """All requirement spaces preserve the distinct joint and acceptance roles.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    consolidation : bool
        Whether the callback observation occurs in consolidation rather than exploration.
    space : RequirementSpace
        Requirement-space policy that defines acceptable, useful, and excluded designs.
    expected : list[bool]
        Independently specified result for the selected case.
    excluded : set[int]
        Expected set of zero-based removal indices passed to the trimmer.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Acceptance and usefulness have separate roles; each requirement space resolves their
    conjunction and exclusion set.

    Regression: Requirement-space mapping conflating viable anchors with requested exclusions.
    """
    points = np.array([[0.1], [0.3], [0.6], [0.9]])
    observed: list[tuple[np.ndarray, set[int]]] = []

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Produce the four literal performance/physical combinations.

        Parameters
        ----------
        values : ndarray of float
            Controlled numeric values supplied by the selected case. Ignored by this controlled
            callback.

        Returns
        -------
        DesignEvaluation
            Fixed four-row evaluation with performance column [-1, -1, 1, 1] and physical column
            [-1, 1, -1, 1].

        Notes
        -----
        Acceptance and usefulness have separate roles; each requirement space resolves their
        conjunction and exclusion set.
        """
        return DesignEvaluation(np.array([[-1], [-1], [1], [1]]), np.array([[-1], [1], [-1], [1]]))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Observe joint anchors and rejected indices at the extension boundary.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.
        viable : ndarray of bool
            Boolean mask of evaluated rows that the selected requirement space protects.
        order : ndarray of int
            Zero-based removal indices, as a vector or a matrix with one removal order per
            column.
        candidate : Box | Sequence[CandidateRegion]
            Current box or component-region sequence supplied at the trimming callback boundary.
        *args : object
            Remaining positional arguments of the wrapped callback interface. Ignored by this
            controlled callback.
        **kwargs : object
            Additional keyword options forwarded by the workflow. Ignored by this controlled
            callback.

        Returns
        -------
        ComponentTrimResult | tuple[Box, float]
            Observe joint anchors and rejected indices at the extension boundary.

        Notes
        -----
        Acceptance and usefulness have separate roles; each requirement space resolves their
        conjunction and exclusion set.
        """
        np.testing.assert_array_equal(viable, expected)
        assert set(order.ravel()) == excluded
        observed.append((viable.copy(), set(order.ravel())))
        if component:
            return ComponentTrimResult(tuple(candidate), np.array([1.0]), (None,))
        return candidate, 1.0

    common = dict(
        requirement_space=space,
        number_samples=4,
        maximum_exploration_iterations=0 if consolidation else 1,
        maximum_consolidation_iterations=1 if consolidation else 0,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
        trimmer=trimmer,
    )
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_exploration=False,
                use_shape_samples_consolidation=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 1)), count, 1
                ),
            ),
        )
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=_fixed_sampler(points)),
        )
    assert result.iterations[0].number_acceptable_and_useful_designs == sum(expected)
    assert observed
    for anchors, removed in observed:
        np.testing.assert_array_equal(anchors, expected)
        assert removed == excluded


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("values", [np.array([[0.9]]), np.array([[0.5 + 1j]])])
def test_sampler_rejects_outside_and_nonreal_rows_before_evaluation(
    component: bool,
    values: NDArray[np.float64] | NDArray[np.complex128],
) -> None:
    """Extension samples must be real and contained in the active candidate.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    values : ndarray of float64 or complex128
        Invalid one-row sampler output: real point 0.9 outside [0.4, 0.6], or complex point 0.5
        + 1j.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Rows must be real and contained in the active candidate before model work begins.

    Regression: Prevent invalid extension samples from reaching either optimizer's evaluator.
    """

    def evaluator(points: FloatArray) -> Never:
        """Make premature evaluator work fail loudly for this boundary controlled test example.

        Parameters
        ----------
        points : ndarray of float
            Controlled design rows in global coordinate order. Ignored by this controlled
            callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        AssertionError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Rows must be real and contained in the active candidate before model work begins.
        """
        raise AssertionError("invalid sample reached evaluator")

    common = dict(
        number_samples=1, maximum_exploration_iterations=0, maximum_consolidation_iterations=1
    )
    with pytest.raises(ValueError, match="sampler"):
        if component:
            optimize_components(
                evaluator,
                Box([0.4], [0.6]),
                Box([0], [1]),
                ComponentLayout(([0],), 1),
                options=ComponentSsoOptions(
                    **common,
                    candidate_sampler=lambda regions, layout, count, rng, *, controls: (
                        SamplingResult(values, np.empty((0, 1)), count, 1)
                    ),
                ),
            )
        else:
            optimize_box(
                evaluator,
                Box([0.4], [0.6]),
                Box([0], [1]),
                options=BoxSsoOptions(
                    **common,
                    sampler=_fixed_sampler(values)
                    if not np.iscomplexobj(values)
                    else lambda box, count, rng: values,
                ),
            )


@pytest.mark.parametrize("component", [False, True])
def test_optimizer_trims_infinite_requirement_rejection(component: bool) -> None:
    """Both optimizers preserve two acceptable rows and remove an explicit rejection.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The explicit rejection score remains sortable and removable while finite satisfied evidence
    is protected.

    Regression: Positive-infinity model rejection breaking trimming or removing acceptable rows.
    """
    points = np.array([[0.2], [0.4], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return finite acceptable measures or the declared positive-infinity rejection.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance -1 where samples <= 0.5 and positive infinity elsewhere.
            Physical deficits are -1; both matrices retain the input shape.

        Notes
        -----
        The explicit rejection score remains sortable and removable while finite satisfied
        evidence is protected.
        """
        performance = np.where(samples <= 0.5, -1.0, np.inf)
        return DesignEvaluation(performance, -np.ones_like(samples))

    common = {
        "maximum_exploration_iterations": 1,
        "maximum_consolidation_iterations": 0,
        "number_samples": 3,
        "growth_rate": 0.0,
        "adaptive_growth": False,
        "apply_leanness": LeannessPolicy.NEVER,
    }
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_exploration=False,
                use_padding=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 1)), count, 1
                ),
            ),
        )
        inside = result.candidate_regions[0].classify(points).is_inside
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=lambda box, count, rng: points),
        )
        inside = result.candidate_box.classify(points)[0]
    np.testing.assert_array_equal(inside, [True, True, False])
    assert result.iterations[0].number_acceptable_designs == 2


@pytest.mark.parametrize("component", [False, True])
def test_runs_from_an_infeasible_initial_design_warn_to_check_it(
    component: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The seed (0.9, 0.9) violates x0**2 <= 0.25 and x1**2 <= 0.25 and lies in a corner.

    Parameters
    ----------
    component : bool
        Whether to exercise component optimization rather than box optimization.
    caplog : pytest.LogCaptureFixture
        Pytest log-capture fixture; its context restores the selected logger level after the
        call.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    No sample near it is acceptable, so both runs end with an invalid consolidation sample and
    report ``no-valid-sample``: the returned region keeps no evaluated witness.

    Regression: Infeasible seeds receiving a successful result without a useful retained witness.
    """

    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([0.25, 0.25]),
    )
    domain = Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    seed = np.array([0.9, 0.9])
    with caplog.at_level(logging.WARNING, logger="designopt.sso"):
        if component:
            result = optimize_components(
                evaluator,
                seed,
                domain,
                ComponentLayout((np.array([0]), np.array([1])), dimension=2),
                options=ComponentSsoOptions(number_samples=50, maximum_iterations=10),
                rng=np.random.default_rng(1),
            )
        else:
            result = optimize_box(
                evaluator,
                seed,
                domain,
                options=BoxSsoOptions(number_samples=50, maximum_iterations=10),
                rng=np.random.default_rng(1),
            )
    assert result.termination_reason == SsoTerminationReason.NO_VALID_SAMPLE
    assert not result.has_useful_retained_evidence
    assert any("initial design" in record.getMessage() for record in caplog.records)
