# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that the box and component SSO workflows give the same result signals.

Each test runs both workflows on the same controlled samples and deficits.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import partial
from typing import Never

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import DeficitScoringPolicy, DesignEvaluation, RequirementSpace
from designoptpy.core.arrays import BoolArray, FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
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
from designoptpy.sso.models import (
    BoxTrimmingStrategy,
    ComponentTrimmingStrategy,
    SsoIterationRecord,
    SsoTerminationReason,
)


def _constant(samples: FloatArray) -> DesignEvaluation:
    """Return one satisfied performance deficit (-1) and no physical column for each row."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _fixed_candidate_sampler(points: FloatArray) -> Callable[..., SamplingResult]:
    """Return a candidate sampler that gives the same rows on every call."""

    def sampler(
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the controlled rows and no padding."""
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


def _good(points: FloatArray) -> DesignEvaluation:
    """Return good and physically feasible labels (-1 deficits) for every row."""
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_sampler(points: ArrayLike) -> Callable[[Box, int, np.random.Generator], FloatArray]:
    """Return a box sampler that gives a fresh copy of the same rows on every call."""
    values = np.asarray(points, dtype=float)
    return lambda box, count, rng: values.copy()


@pytest.mark.parametrize("component", [False, True])
def test_workflow_retained_scores_use_the_same_scoring_policy(component: bool) -> None:
    """Both workflows retain design scores from the configured scoring policy."""
    points = np.array([[0.2], [0.5], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficits [[4, 0], [3, 3], [-1, -1]]."""
        return DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((len(samples), 0)))

    common = dict(
        number_samples=3,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        save_design_score=True,
        save_is_good_performance=True,
        apply_leanness=LeannessPolicy.NEVER,
        adaptive_growth=False,
        performance_scoring=DeficitScoringPolicy(score_bad="worst-case"),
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
    # Worst-case aggregation scores the rows [4, 0], [3, 3], and [-1, -1] as 4, 3, and -1.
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
    ({"save_evaluation_metadata": True}, {"evaluation_metadata"}),
    ({"save_evaluation": True}, {"evaluation", "evaluation_metadata"}),
]


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize(("flags", "retained"), _RETENTION_EXPECTATIONS)
def test_retention_flags_select_only_requested_observations(
    component: bool, flags: dict[str, bool], retained: set[str]
) -> None:
    """Each retention flag keeps only its requested observation; other fields stay None."""
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficit samples - 0.5 and the metadata cost [2, 3]."""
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
        # The rows 0.2 and 0.8 give the deficits -0.3 and 0.3 against the limit 0.5.
        "design_score": [-0.3, 0.3],
        "is_good_performance": [True, False],
        "is_physically_feasible": [True, True],
        "is_acceptable": [True, False],
        "is_useful": [True, True],
    }
    for name in (
        "evaluated_samples",
        "evaluation",
        "evaluation_metadata",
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
        elif name == "evaluation_metadata":
            np.testing.assert_array_equal(value["cost"], [2, 3])
        elif name in {"evaluated_samples", "design_score"}:
            np.testing.assert_allclose(value, expected[name], atol=1e-12)
        else:
            np.testing.assert_array_equal(value, expected[name])


def test_iteration_record_snapshots_retained_observations() -> None:
    """An iteration record keeps read-only copies, so caller edits cannot change it."""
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
    """Run one exploration iteration with a one-pass trimming cap on a good and a bad row."""
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficit samples - 0.5, so 0.2 is good and 0.8 is bad."""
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
    """A wrapped built-in trimmer cannot change or waive the workflow pass cap."""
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
    """A custom trimmer receives the configured pass cap and diagnostic-retention choice."""
    received: list[object] = []
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return the performance deficit samples - 0.5, so 0.2 is good and 0.8 is bad."""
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
            """Record the received controls and call the built-in trimmer."""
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
            """Record the received controls and call the built-in trimmer."""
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
def test_workflow_evaluation_budget_spans_iterations(component: bool) -> None:
    """The evaluated-design cap spans all iterations, not each iteration."""
    common = dict(
        number_samples=1,
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=0,
        maximum_function_evaluations=1,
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
    # One admitted row exhausts the budget of the whole run.
    assert sum(item.number_evaluated_samples for item in result.iterations) == 1
    assert result.termination_reason is SsoTerminationReason.EVALUATION_LIMIT


def _useful_below(samples: FloatArray) -> DesignEvaluation:
    """Return good rows that are physically feasible only up to x0 = 0.6."""
    return DesignEvaluation(-np.ones((len(samples), 1)), samples[:, :1] - 0.6)


def _end_only_run(component: bool, iterations: int, maximum_evaluations: int | None) -> Box:
    """Run END_ONLY consolidation on [0, 1] and return the box of the result."""
    common = dict(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=iterations,
        number_samples=8,
        apply_leanness=LeannessPolicy.END_ONLY,
        maximum_function_evaluations=maximum_evaluations,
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
def test_end_only_leanness_applies_after_an_evaluation_stop(component: bool) -> None:
    """A run stopped by its evaluation cap still applies the requested final leanness."""
    # The cap of 8 rows admits one 8-row consolidation iteration and then stops the run.
    # Without final leanness, the box would keep its infeasible part above x0 = 0.6.
    capped = _end_only_run(component, 3, 8)
    uncapped = _end_only_run(component, 1, None)
    np.testing.assert_allclose(capped.as_array(), uncapped.as_array(), rtol=0, atol=1e-12)
    assert capped.upper[0] < 1.0


@pytest.mark.parametrize("component", [False, True])
def test_total_and_phase_budgets_count_actual_evaluated_rows(component: bool) -> None:
    """Total and phase evaluation caps stop the run before its iteration limits."""
    evaluated_rows = 0

    def counting(points: FloatArray) -> DesignEvaluation:
        """Count the evaluated rows independently of the optimizer diagnostics."""
        nonlocal evaluated_rows
        evaluated_rows += len(points)
        return _good(points)

    kwargs = dict(
        number_samples=3,
        maximum_exploration_iterations=4,
        maximum_consolidation_iterations=4,
        maximum_function_evaluations=9,
        # The exploration cap refuses the second exploration batch. Consolidation runs two
        # batches until the total cap of 9 and the consolidation cap of 6 refuse the third.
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
    # Every triggered reason is kept, in SsoTerminationReason priority. The exploration cap
    # is not named, because the run has a consolidation phase.
    assert result.termination_reasons == (
        SsoTerminationReason.CONSOLIDATION_COMPLETE,
        SsoTerminationReason.EVALUATION_LIMIT,
        SsoTerminationReason.CONSOLIDATION_EVALUATION_LIMIT,
    )


@pytest.mark.parametrize("component", [False, True])
def test_adaptation_uses_the_actual_pre_growth_measure(component: bool) -> None:
    """Growth-rate adaptation does not take the trimmed measure as the previous measure."""
    points = np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    domain, initial, trimmed = (
        Box([0, 0], [1, 1]),
        Box([0.4, 0.4], [0.6, 0.6]),
        Box([0.35, 0.35], [0.65, 0.65]),
    )

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Return three good rows and one bad row, so the purity is 0.75."""
        return DesignEvaluation(np.array([[-1], [-1], [-1], [1]]), -np.ones((4, 1)))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Return the trimmed geometry with the measure 0.09."""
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
    # Growth takes the measure from 0.04 to 0.16 and the trim to 0.09, with purity 0.75.
    # The volume adaptation of this evidence gives 0.120742.
    assert result.iterations[1].growth_rate == pytest.approx(0.120742, abs=1e-6)


@pytest.mark.parametrize("component", [False, True])
def test_trimmed_iteration_times_order_trim_and_leanness_apart(component: bool) -> None:
    """Iteration timings report the removal order, the trim, and leanness as separate stages."""

    def disk(samples: FloatArray) -> DesignEvaluation:
        """Accept the designs inside the disk of radius sqrt(0.5)."""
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
    assert timings.trimming_order is not None and timings.trimming_order > 0.0
    assert timings.trim is not None and timings.trim > 0.0
    assert timings.leanness is not None and timings.leanness > 0.0
    # A stage that did not run is None (box runs have no shape or prepare stage), so only
    # the recorded stages enter the sum.
    recorded = [
        value
        for value in (
            timings.adapt_growth_rate,
            timings.grow,
            timings.generate,
            timings.evaluate,
            timings.label,
            timings.count,
            timings.shape,
            timings.prepare,
            timings.trimming_order,
            timings.trim,
            timings.leanness,
            timings.measure,
            timings.convergence,
        )
        if value is not None
    ]
    assert sum(recorded) <= timings.total


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_no_trim_consolidation_uses_latest_useful_evidence(
    component: bool, policy: LeannessPolicy
) -> None:
    """Final leanness after consolidation keeps the useful rows 0.7 and 0.9 only."""
    points = np.array([[0.1], [0.2], [0.7], [0.9]])

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Return good rows that are physically feasible only above 0.6."""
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
    """Final leanness uses the accepted candidate after a later growth rollback."""

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return the box ends below a lower bound of 0.25, else two midpoints 0.5."""
        return box.as_array().copy() if box.lower[0] < 0.25 else np.array([[0.5], [0.5]])

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Return a good deficit only within 0.05 of the midpoint 0.5."""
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
    # The rejected second batch, at 0.2 and 0.8, cannot authorize cuts of the accepted box.
    np.testing.assert_allclose(box.as_array(), [[0.3], [0.7]], atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_partial_trim_search_records_honest_iteration_evidence(component: bool) -> None:
    """A one-pass full-search cap reports an incomplete search, not convergence."""
    points = np.array([[0.2], [0.8]])

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Return the performance deficit values - 0.5, so 0.2 is viable and 0.8 is excluded."""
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
    # Removing the observed rejection does not prove that every anchor and order was searched.
    assert result.iterations[0].residual_exclusions == 0
    if component:
        assert result.iterations[0].trimming_timings is not None


@pytest.mark.parametrize("component", [False, True])
def test_custom_trim_unknown_work_facts_remain_unavailable(component: bool) -> None:
    """Work facts that a custom trimmer omits stay None, not a completed search."""

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Return the performance deficit points - 0.5, so 0.8 is a requested exclusion."""
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Return the candidate unchanged and report no search work facts."""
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
    # The workflow can count residual exclusions but cannot infer unreported pass counts.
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
    """Each requirement space gives the trimmer its own viable anchors and exclusions."""
    points = np.array([[0.1], [0.3], [0.6], [0.9]])
    observed: list[tuple[np.ndarray, set[int]]] = []

    def evaluator(values: FloatArray) -> DesignEvaluation:
        """Return the four combinations of good or bad and feasible or infeasible."""
        return DesignEvaluation(np.array([[-1], [-1], [1], [1]]), np.array([[-1], [1], [-1], [1]]))

    def trimmer(
        samples: FloatArray,
        viable: BoolArray,
        order: IntArray,
        candidate: Box | Sequence[CandidateRegion],
        *args: object,
        **kwargs: object,
    ) -> ComponentTrimResult | tuple[Box, float]:
        """Record the viable mask and the removal indices that the trimmer receives."""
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
    """Sampler rows outside the candidate or with complex values fail before evaluation."""

    def evaluator(points: FloatArray) -> Never:
        """Fail if a sample reaches the evaluator."""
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
    """A positive-infinity rejection is trimmed, and both acceptable rows are kept."""
    points = np.array([[0.2], [0.4], [0.8]])

    def evaluator(samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied deficit up to 0.5 and positive infinity above it."""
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
    """A run from an infeasible initial design ends with no-valid-sample and a warning."""

    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([0.25, 0.25]),
    )
    domain = Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    # The seed violates x0**2 <= 0.25 and x1**2 <= 0.25 and lies in a corner,
    # so no sample near it is acceptable.
    seed = np.array([0.9, 0.9])
    with caplog.at_level(logging.WARNING, logger="designoptpy.sso"):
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
