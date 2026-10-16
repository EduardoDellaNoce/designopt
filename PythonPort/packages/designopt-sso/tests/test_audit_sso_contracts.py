"""Test scoring and work limits in solution space optimization (SSO).

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from designopt.core import DeficitScoringPolicy
from designopt.sso import (
    Box,
    BoxSsoOptions,
    BoxTrimmingControls,
    CompensationEvaluator,
    CompensationOptimizationStep,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimmingControls,
    DesignEvaluation,
    FastForwardEvaluator,
    GeometryWorkPolicy,
    LeannessPolicy,
    MeasureDeficitOptions,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    PlanarRegion,
    SamplingControls,
    SamplingResult,
    TrimmingPasses,
    evaluate,
    label_evaluation,
    optimize_box,
    optimize_components,
    score_threshold_decision,
    trim_box,
    trim_components,
)
from designopt.sso._component_trimming import (
    ComponentTrimResult,
    CutDiagnostics,
    choose_component_trim_result,
)
from designopt.sso._sample_contracts import _binary_labels, _points, _trim_inputs
from designopt.sso._workflow_policy import _adapt_growth, _reconcile_termination
from designopt.sso.models import SsoTerminationReason


def _fixed_candidate_sampler(points: np.ndarray) -> Callable[..., SamplingResult]:
    """Return a candidate sampler that supplies the same controlled rows on every call."""

    def sampler(
        regions: object,
        layout: object,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return the controlled rows and no padding."""
        return SamplingResult(points, np.empty((0, points.shape[1])), count, 1)

    return sampler


@pytest.mark.parametrize(
    "minimum,maximum", [(3, 1), ((0, 3), 1), (1, (2, 0)), ((0, 2), (3, 1)), ((0, 0, 4), (3, 3))]
)
def test_padding_rejects_scalar_and_repeat_last_crossings(minimum: object, maximum: object) -> None:
    """Contradictory schedules are rejected before any workflow is started."""
    with pytest.raises(ValueError, match="minimum_padding"):
        ComponentSsoOptions(minimum_padding=minimum, maximum_padding=maximum)


def test_unlimited_padding_and_resolved_hard_bound_are_consistent() -> None:
    """An absent maximum permits supplementation while bounded schedules stay ordered."""
    unlimited = ComponentSsoOptions(minimum_padding=(1, 4))
    assert unlimited.padding_limits(7) == (4, None)
    bounded = ComponentSsoOptions(minimum_padding=(0, 2), maximum_padding=(3, 2, 4))
    assert bounded.padding_limits(8) == (2, 4)


def test_phase_planning_uses_unbounded_python_integer_arithmetic() -> None:
    """An enormous first batch cannot fit a small total evaluation budget."""
    options = BoxSsoOptions(number_samples=(2**64, 1), maximum_function_evaluations=2)
    assert options.phase_iterations() == (0, 0)
    options = BoxSsoOptions(number_samples=(2, 3), maximum_function_evaluations=19)
    assert options.phase_iterations() == (3, 3)


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _compensation(base: Callable = _constant, **options: object) -> CompensationEvaluator:
    """Keep coordinate zero fixed in A space and adjust coordinate one in B space.

    The B-space search starts at the literal 0.2. The Boolean role mask selects fixed A coordinates.
    """
    return CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=[0.2],
        use_b_space_center=False,
        use_closest_evaluated=False,
        **options,
    )


@pytest.mark.parametrize("full_input", [False, True])
def test_compensation_full_bounds_reject_outside_a_before_base_work(full_input: bool) -> None:
    """Full-design domains constrain caller-fixed A coordinates in either input form.

    A remains fixed by the caller.
    B can change during compensation, but cannot admit an outside A row.
    """

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if an outside A row reaches the expensive model boundary."""
        raise AssertionError("base work for outside A")

    evaluator = _compensation(unexpected, accept_full_space_sample=full_input)
    rows = [[1.01, 0.2]] if full_input else [[1.01]]
    with pytest.raises(ValueError, match="A-space"):
        evaluator.evaluate(np.asarray(rows))


def test_compensation_accepts_exact_a_boundaries_and_b_only_domain() -> None:
    """Inclusive full A boundaries and undeclared A bounds use deliberate policies."""
    result = _compensation().evaluate(np.array([[0.0], [1.0]]))
    assert np.all(result.performance_deficit < 0)
    b_only = CompensationEvaluator(_constant, [True, False], [0.2], [0.2])
    assert np.all(b_only.evaluate(np.array([[100.0]])).performance_deficit < 0)


def test_compensation_empty_schema_is_known_or_explicitly_unavailable() -> None:
    """Empty work preserves declared or previously observed deficit widths."""
    declared = _compensation(requirement_widths=(2, 1))
    result = declared.evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 2)
    assert result.physical_feasibility_deficit.shape == (0, 1)
    assert result.metadata.number_of_evaluations.shape == (0,)
    assert result.metadata.model_work.total_rows == 0
    observed = _compensation()
    observed.evaluate(np.array([[0.5]]))
    assert observed.evaluate(np.empty((0, 1))).performance_deficit.shape == (0, 1)
    with pytest.raises(ValueError, match="requirement_widths"):
        _compensation().evaluate(np.empty((0, 1)))


def test_fast_forward_numeric_config_is_snapshotted_and_pickle_remains_read_only() -> None:
    """Changes to caller arrays cannot alter the read-only evaluator's effective deficits."""
    default = np.array([-2.0])
    lower = np.array([-3.0])
    evaluator = FastForwardEvaluator(performance_lower=lower, performance_default_deficit=default)
    lower[0], default[0] = 100, 4
    result = evaluator.evaluate(np.array([[0.0]]))
    np.testing.assert_allclose(result.performance_deficit, [[-2]], rtol=0, atol=1e-12)
    for record in (evaluator, pickle.loads(pickle.dumps(evaluator))):
        with pytest.raises(ValueError):
            record.performance_default_deficit[0] = 3
        with pytest.raises(ValueError):
            record.performance_lower[0] = 3


def test_custom_score_reverses_ranking_without_changing_labels() -> None:
    """Worst-case ranking changes the controlled violation order while deficits own labels."""
    evaluation = DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((3, 0)))
    ordinary = label_evaluation(evaluation)
    custom = label_evaluation(evaluation, performance_scoring=DeficitScoringPolicy(score_bad="max"))
    assert ordinary.score[0] < ordinary.score[1]
    assert custom.score[0] > custom.score[1]
    np.testing.assert_array_equal(custom.is_good_performance, [False, False, True])
    np.testing.assert_array_equal(custom.is_acceptable, ordinary.is_acceptable)


@pytest.mark.parametrize("component", [False, True])
def test_workflow_retained_scores_use_the_same_scoring_policy(component: bool) -> None:
    """Both geometry workflows retain the configured ranking and deficit labels."""
    points = np.array([[0.2], [0.5], [0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return controlled deficits whose ranking is known by inspection."""
        return DesignEvaluation([[4, 0], [3, 3], [-1, -1]], np.empty((len(samples), 0)))

    common = dict(
        number_samples=3,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        save_design_score=True,
        save_labels=True,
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
    np.testing.assert_array_equal(record.labels.is_good_performance, [False, False, True])


def test_custom_score_sign_does_not_own_satisfaction_labels() -> None:
    """An arbitrary ranking sign cannot turn satisfied deficits into violations."""

    def signed(deficit: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Give good rows a positive rank and bad rows a negative rank."""
        return np.where(np.all(deficit <= 0, axis=1), 10.0, -10.0)

    labels = label_evaluation(
        DesignEvaluation([[-1], [1]], np.empty((2, 0))),
        performance_scoring=DeficitScoringPolicy(score_good=signed, score_bad=signed),
    )
    np.testing.assert_array_equal(labels.is_good_performance, [True, False])
    np.testing.assert_allclose(labels.score, [10, -10], atol=1e-12, rtol=0)


@pytest.mark.parametrize("channel", ["performance", "physical"])
def test_threshold_decision_uses_the_configured_channel_scoring(channel: str) -> None:
    """The literal worst-case score three belongs to the band while Euclidean does not."""
    deficits = np.array([[3.0, 3.0]])
    empty = np.empty((1, 0))
    evaluation = DesignEvaluation(
        deficits if channel == "performance" else empty,
        deficits if channel == "physical" else empty,
    )
    band = {f"{channel}_threshold": (2.5, 3.5)}
    samples = np.zeros((1, 1))
    assert not score_threshold_decision(samples, evaluation, **band)[0]
    assert score_threshold_decision(
        samples, evaluation, **band, **{f"{channel}_scoring": DeficitScoringPolicy(score_bad="max")}
    )[0]


def _capped_trim_run(component: bool, trimmer: Callable[..., object]) -> object:
    """Run one exploration iteration with a one-pass cap and a controlled kept/excluded pair."""
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Classify the lower point good and the upper point bad."""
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
    """Wrapping a built-in trimmer cannot waive or change the workflow pass cap."""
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
    """A custom trimmer receives the configured pass cap, geometry limit, and retention choice."""
    received: list[object] = []
    points = np.array([[0.2], [0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Classify the lower point good and the upper point bad."""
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

        def component_trimmer(*args: object, controls: object, **kwargs: object) -> object:
            """Record the received controls and delegate to the built-in trimmer."""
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
                geometry_work=GeometryWorkPolicy(maximum_cells=77),
                save_trimming_diagnostics=True,
                trimmer=component_trimmer,
            ),
        )
        expected: object = ComponentTrimmingControls(
            maximum_passes=3,
            geometry_work=GeometryWorkPolicy(maximum_cells=77),
            retain_diagnostics=True,
        )
    else:

        def box_trimmer(*args: object, controls: object, **kwargs: object) -> object:
            """Record the received controls and delegate to the built-in trimmer."""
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


def test_capped_custom_trimmer_must_report_its_completed_passes() -> None:
    """A capped trim result without pass evidence cannot be reported as complete work."""

    def unreported(
        samples: object,
        is_viable: object,
        order: object,
        candidate_box: Box,
        *,
        measure: object,
        slack: float,
        passes: object,
        controls: BoxTrimmingControls,
    ) -> tuple[Box, float]:
        """Return the input box without completed-pass or completeness evidence."""
        return candidate_box, 1.0

    with pytest.raises(ValueError, match="passes_completed"):
        optimize_box(
            _constant,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                trimmer=unreported,
                maximum_trimming_passes=1,
                number_samples=2,
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                adaptive_growth=False,
            ),
        )


def test_component_chooser_uses_final_counts_independently_of_cut_history() -> None:
    """Repeated overlapping diagnostics cannot outweigh the best final population."""
    region = (PlanarRegion(Box([0], [1])),)
    diagnostic = CutDiagnostics(0, None, 2, 0, 1, 2, 1, 1)
    incumbent = ComponentTrimResult(
        region, np.array([1.0]), (None,), final_viable_inside=3, final_nonexcluded_inside=3
    )
    candidate = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic, diagnostic),
        final_viable_inside=2,
        final_nonexcluded_inside=2,
    )
    assert not choose_component_trim_result(incumbent, candidate)
    equivalent = ComponentTrimResult(
        region,
        np.array([1.0]),
        (None,),
        (diagnostic,),
        final_viable_inside=3,
        final_nonexcluded_inside=3,
    )
    assert not choose_component_trim_result(incumbent, equivalent)
    no_cut = trim_components([[0.2], [0.5]], [True, False], [], region, ComponentLayout(([0],), 1))
    assert no_cut.final_viable_inside == 1
    assert no_cut.final_nonexcluded_inside == 2


def test_multifidelity_work_cap_preflights_high_rows_and_reports_actual_low_work() -> None:
    """A two-row cap permits low work and rejects selected high work before calling it."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if high-fidelity work crosses the hard operation cap."""
        raise AssertionError("unexpected high model work")

    evaluator = MultiFidelityEvaluator(
        _constant,
        unexpected,
        lambda samples, result: np.ones(2, dtype=bool),
        model_work=ModelWorkPolicy(2),
    )
    with pytest.raises(ModelWorkLimitError) as caught:
        evaluator.evaluate(np.array([[0.0], [1.0]]))
    assert caught.value.summary.total_rows == 2
    assert caught.value.summary.low_rows == 2
    assert caught.value.summary.high_rows == 0
    complete = MultiFidelityEvaluator(
        _constant, _constant, lambda samples, result: np.array([True, False])
    ).evaluate(np.array([[0.0], [1.0]]))
    assert complete.metadata.model_work.total_rows == 3
    assert complete.metadata.model_work.high_rows == 1


def test_compensation_work_cap_covers_initial_and_solver_trials() -> None:
    """Every actual compensation model row consumes the same operation budget."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record model rows and supply a positive requirement."""
        observed.extend(samples.copy())
        return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def solver(
        callback: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: object,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Try another B design after the known initial trial."""
        callback(np.array([0.4]))
        callback(np.array([0.6]))
        raise AssertionError("third actual row must be rejected")

    with pytest.raises(ModelWorkLimitError) as caught:
        _compensation(base, optimizer=solver, model_work=ModelWorkPolicy(2)).evaluate(
            np.array([[0.5]])
        )
    assert len(observed) == 2
    assert caught.value.summary.base_rows == 2


def test_compensation_reuses_known_successful_solver_design_without_new_model_work() -> None:
    """Owned successful evaluation evidence is reused for final result verification."""
    observed: list[np.ndarray] = []

    def base(samples: np.ndarray) -> DesignEvaluation:
        """Record actual rows and satisfy the known compensated design."""
        observed.extend(samples.copy())
        return _constant(samples)

    def solver(
        callback: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        scoring: object,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Return already evaluated successful evidence for the identical design."""
        result = callback(initial)
        return CompensationOptimizationStep(initial, result, -1)

    result = _compensation(
        base, optimizer=solver, skip_optimization_if_feasible=False, model_work=ModelWorkPolicy(1)
    ).evaluate(np.array([[0.5]]))
    assert len(observed) == 1
    assert result.metadata.model_work.total_rows == 1
    np.testing.assert_array_equal(result.metadata.number_of_evaluations, [1])


def test_plain_evaluation_model_work_cap_precedes_leaf_model_call() -> None:
    """An underlying-model batch exceeding its model-row allowance is rejected without work."""

    def unexpected(samples: np.ndarray) -> DesignEvaluation:
        """Fail if an inadmissible underlying-model batch reaches its model."""
        raise AssertionError("unexpected leaf work")

    with pytest.raises(ModelWorkLimitError) as caught:
        evaluate(unexpected, np.array([[0.0], [1.0]]), model_work=ModelWorkPolicy(1))
    assert caught.value.summary.total_rows == 0


@pytest.mark.parametrize("component", [False, True])
def test_workflow_model_budget_spans_iterations_and_keeps_compact_work(component: bool) -> None:
    """A run returns its retained geometry and actual-work summary at the model cap."""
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


@pytest.mark.parametrize("leanness", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_final_leanness_after_a_pure_consolidation_sample_keeps_only_the_useful_row(
    leanness: LeannessPolicy,
) -> None:
    """Final leanness uses the evidence of a consolidation sample that needed no main trim."""
    points = np.array([[0.2, 0.2], [0.8, 0.8]])
    domain = Box([0, 0], [1, 1])
    result = optimize_components(
        lambda samples: DesignEvaluation([[-1], [-1]], [[-1], [1]]),
        domain,
        domain,
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            consolidation_purity=0.5,
            adaptive_growth=False,
            apply_leanness=leanness,
            use_shape_samples_consolidation=False,
            candidate_sampler=_fixed_candidate_sampler(points),
        ),
    )
    assert result.termination_reason is SsoTerminationReason.ITERATION_LIMIT
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify(points).is_inside, [True, False]
    )


def test_shared_termination_reconciliation_preserves_observed_reason_precedence() -> None:
    """Exact caps classify evaluation limits while convergence and incomplete work persist."""
    options = BoxSsoOptions(number_samples=2, maximum_function_evaluations=4)
    assert (
        _reconcile_termination(SsoTerminationReason.ITERATION_LIMIT, options, 4, 1, 1)
        is SsoTerminationReason.EVALUATION_LIMIT
    )
    for reason in (
        SsoTerminationReason.CONVERGED,
        SsoTerminationReason.WORK_LIMIT,
        SsoTerminationReason.INVALID_SAMPLE,
        SsoTerminationReason.NOT_RUN,
    ):
        assert _reconcile_termination(reason, options, 4, 1, 1) is reason


def test_geometry_policy_rejects_invalid_work_limit() -> None:
    """Geometric work uses a positive cell-count unit."""
    with pytest.raises(ValueError, match="maximum_cells"):
        GeometryWorkPolicy(0)


def test_omitted_cut_history_keeps_the_generated_diagnostic_count() -> None:
    """Trimming keeps its useful geometry and count summary when history is not retained."""
    result = trim_components(
        [[0.2], [0.6], [0.8]],
        [True, False, False],
        [[1, 2], [2, 1]],
        (PlanarRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        passes="single",
        controls=ComponentTrimmingControls(retain_diagnostics=False),
    )
    assert result.diagnostics == ()
    assert result.diagnostics_generated >= 1
    assert result.regions[0].classify([[0.2]]).is_inside[0]
    assert result.final_viable_inside == 1


def test_array_record_equality_compares_numeric_content_and_shape() -> None:
    """Read-only numeric evaluator options have exact, unambiguous value equality."""
    policy = MeasureDeficitOptions(normalization_factor=1.0)
    config = dict(performance_deficit_options=policy, physical_deficit_options=policy)
    left = FastForwardEvaluator(performance_default_deficit=np.array([-1, -2]), **config)
    equal = FastForwardEvaluator(performance_default_deficit=np.array([-1, -2]), **config)
    different = FastForwardEvaluator(performance_default_deficit=np.array([-1, -3]), **config)
    shaped = FastForwardEvaluator(performance_default_deficit=np.array([[-1, -2]]), **config)
    assert left == equal
    assert left != different
    assert left != shaped


@pytest.mark.parametrize("labels", [[np.nan], [2], [1j], ["yes"]])
def test_shared_binary_contract_rejects_false_membership_evidence(labels: object) -> None:
    """Invalid raw labels cannot silently become region membership."""
    with pytest.raises(ValueError, match="is_inside"):
        _binary_labels(labels, 1)


def test_shared_point_contract_rejects_nonfinite_design_coordinates() -> None:
    """A NaN or infinite coordinate is rejected at the common sample boundary."""
    with pytest.raises(ValueError, match="samples"):
        _points([[np.inf]], 1)


@pytest.mark.parametrize("order", [[1.0], [2], [-1]])
def test_shared_trim_contract_rejects_unusable_removal_indices(order: object) -> None:
    """Fractional storage and outside indices cannot address evaluated samples."""
    with pytest.raises(ValueError, match="order"):
        _trim_inputs([[0.2], [0.8]], [True, False], order, 1, "is_viable")


def test_shared_growth_policy_clips_custom_factor_to_configured_range() -> None:
    """A configured growth function stays within factor and rate bounds."""
    options = BoxSsoOptions(growth_adaptation=lambda purity, target, dimension, fraction: 2.0)
    actual = _adapt_growth(0.1, 0.5, 2.0, 1.0, 1, options)
    assert actual == pytest.approx(0.15, abs=1e-12)


def test_default_numeric_config_equality_treats_matching_unavailable_markers_consistently() -> None:
    """Independent default snapshots compare equal despite matching normalization sentinels."""
    assert FastForwardEvaluator() == FastForwardEvaluator()
