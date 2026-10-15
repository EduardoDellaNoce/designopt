"""Check operation budgets, compensation evidence, and streamed batch behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Never

import numpy as np
import pytest

from designopt.sso import (
    BatchCase,
    BoundingBoxRegion,
    Box,
    CompensationEvaluator,
    CompensationScoring,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimResult,
    DesignEvaluation,
    LeannessPolicy,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    ShapeType,
    SsoResourcePolicy,
    optimize_components,
    sample_individual_feasible,
    scipy_compensation_optimizer,
)
from designopt.sso._component_regions import sample_component_shapes
from designopt.sso._geometry_policy import GeometryUnavailableError
from designopt.sso._work import _SamplingWork
from designopt.sso.batch import (
    batch_sso_stochastic_analysis,
    iter_batch,
    iter_batch_sso_stochastic_analysis,
    run_batch,
    sso_stochastic_options,
)
from designopt.sso.models import FloatArray, SsoTerminationReason
from designopt.sso.regions.base import TrimmingGeometryUnavailableError


def accepted(samples: FloatArray) -> DesignEvaluation:
    """Accept every design through a satisfied performance requirement."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class AcceptedEvaluator:
    """Supply the public evaluator protocol for batch fixtures."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a satisfied performance requirement for every input row."""
        return accepted(samples)


@pytest.mark.parametrize("phase", ["exploration", "consolidation"])
@pytest.mark.parametrize(
    ("resources", "minimum", "token"),
    [
        (SsoResourcePolicy(maximum_proposal_rows=1), 5, "maximum_proposal_rows"),
        (
            SsoResourcePolicy(maximum_proposal_rows=100, maximum_memory_bytes=70),
            10,
            "maximum_memory_bytes",
        ),
        (
            SsoResourcePolicy(maximum_proposal_rows=100, maximum_memory_bytes=70),
            1,
            "maximum_memory_bytes",
        ),
    ],
)
def test_padding_is_admitted_before_sampler_work_in_each_phase(
    phase: str,
    resources: SsoResourcePolicy,
    minimum: int,
    token: str,
) -> None:
    """Reject excessive padding before generation, including the purity shortcut."""
    generated = []

    def padding_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Record generated rows independently of optimizer diagnostics."""
        del rng
        generated.append(count)
        return np.full((count, box.dimension), 0.5)

    domain = Box([0], [1])
    options = ComponentSsoOptions(
        maximum_exploration_iterations=int(phase == "exploration"),
        maximum_consolidation_iterations=int(phase == "consolidation"),
        number_samples=1,
        minimum_padding=minimum,
        maximum_padding=minimum,
        padding_sampler=padding_sampler,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        apply_leanness=LeannessPolicy.NEVER,
        resources=resources,
    )
    with pytest.raises(OverflowError, match=token):
        optimize_components(
            accepted,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=options,
            rng=np.random.default_rng(4),
        )
    assert not generated


def test_component_report_includes_padding_proposals_on_purity_shortcut() -> None:
    """Count one primary local proposal and five supplemental full-design rows."""
    domain = Box([0], [1])
    result = optimize_components(
        accepted,
        domain,
        domain,
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            number_samples=1,
            minimum_padding=5,
            maximum_padding=5,
            use_shape_samples_consolidation=False,
            apply_leanness=LeannessPolicy.NEVER,
            resources=SsoResourcePolicy(maximum_proposal_rows=6),
        ),
        rng=np.random.default_rng(4),
    )
    record = result.iterations[0]
    assert record.sampler_proposals == 6
    assert record.number_padding_samples_generated == 5
    assert record.number_shape_samples_used == 0
    assert record.purity == pytest.approx(1.0)


def test_padding_limit_is_shared_across_iterations() -> None:
    """Reject the next supplement when prior completed sampling consumed its allowance."""
    generated = []

    def padding_sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Record full-design supplement rows when admitted."""
        del rng
        generated.append(count)
        return np.full((count, box.dimension), 0.5)

    domain = Box([0], [1])
    with pytest.raises(OverflowError, match="maximum_proposal_rows"):
        optimize_components(
            accepted,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=0,
                maximum_consolidation_iterations=2,
                number_samples=1,
                minimum_padding=3,
                maximum_padding=3,
                padding_sampler=padding_sampler,
                use_shape_samples_consolidation=False,
                apply_leanness=LeannessPolicy.NEVER,
                resources=SsoResourcePolicy(maximum_proposal_rows=7),
            ),
            rng=np.random.default_rng(4),
        )
    assert sum(generated) == 3


def shape_regions(*, second_has_definition: bool = True) -> tuple[PlanarRegion, PlanarRegion]:
    """Make two unit components with manually specified boundary rows."""
    definition = RegionDefinition([[0.0], [1.0]], [True, True], [True, True])
    return (
        PlanarRegion(Box([0], [1]), definition=definition),
        PlanarRegion(
            Box([0], [1]),
            definition=definition if second_has_definition else None,
        ),
    )


def test_simple_shape_completion_admits_and_counts_local_rows() -> None:
    """Two missing component coordinates require two local completion proposals."""
    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)
    generator = np.random.default_rng(9)
    initial_state = generator.bit_generator.state
    with pytest.raises(OverflowError, match="maximum_proposal_rows"):
        sample_component_shapes(
            shape_regions(second_has_definition=False),
            layout,
            domain,
            ShapeType.SIMPLE,
            generator,
            work=_SamplingWork(SsoResourcePolicy(maximum_proposal_rows=1)),
        )
    assert generator.bit_generator.state == initial_state
    work = _SamplingWork(SsoResourcePolicy(maximum_proposal_rows=2))
    rows = sample_component_shapes(
        shape_regions(second_has_definition=False),
        layout,
        domain,
        ShapeType.SIMPLE,
        generator,
        work=work,
    )
    assert rows.shape == (2, 2)
    assert np.all(domain.classify(rows)[0])
    assert np.min(rows[:, 0]) == pytest.approx(0.0)
    assert np.max(rows[:, 0]) == pytest.approx(1.0)
    assert work.proposals == 2


def test_advanced_shapes_bound_and_report_native_complement_work() -> None:
    """Two boundaries per component require eight local complement proposals."""
    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)
    generator = np.random.default_rng(9)
    initial_state = generator.bit_generator.state
    with pytest.raises(OverflowError, match="maximum_proposal_rows"):
        sample_component_shapes(
            shape_regions(),
            layout,
            domain,
            ShapeType.ADVANCED,
            generator,
            work=_SamplingWork(SsoResourcePolicy(maximum_proposal_rows=3)),
        )
    assert generator.bit_generator.state == initial_state
    work = _SamplingWork(SsoResourcePolicy(maximum_proposal_rows=8))
    rows = sample_component_shapes(
        shape_regions(),
        layout,
        domain,
        ShapeType.ADVANCED,
        generator,
        work=work,
    )
    assert rows.shape == (4, 2)
    assert np.all(domain.classify(rows)[0])
    assert work.proposals == 8


@pytest.mark.parametrize("phase", ["exploration", "consolidation"])
def test_advanced_shapes_share_primary_proposals_in_each_phase(phase: str) -> None:
    """Charge primary and complement proposals to one iteration and operation budget."""
    generated = []

    def sampler(
        regions: object,
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
    ) -> SamplingResult:
        """Return controlled feasible designs with truthful local proposal units."""
        del regions, rng
        generated.append(count * len(layout.indices))
        return SamplingResult(
            np.full((count, layout.dimension), 0.5),
            np.empty((0, layout.dimension)),
            count * len(layout.indices),
            1,
        )

    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)

    # A lower purity target can skip consolidation shape construction. A strict
    # target with one bad row keeps that path active without adaptive rollback.
    def mixed(samples: FloatArray) -> DesignEvaluation:
        """Reject one primary row so consolidation must construct shape evidence."""
        deficits = -np.ones((len(samples), 1))
        deficits[-1, 0] = 1.0
        return DesignEvaluation(deficits, np.empty((len(samples), 0)))

    options = dict(
        maximum_exploration_iterations=int(phase == "exploration"),
        maximum_consolidation_iterations=int(phase == "consolidation"),
        number_samples=2,
        candidate_sampler=sampler,
        use_padding=False,
        shape_type=ShapeType.ADVANCED,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    with pytest.raises(OverflowError, match="maximum_proposal_rows"):
        optimize_components(
            mixed,
            shape_regions(),
            domain,
            layout,
            options=ComponentSsoOptions(
                **options, resources=SsoResourcePolicy(maximum_proposal_rows=4)
            ),
            rng=np.random.default_rng(2),
        )
    assert sum(generated) == 4
    generated.clear()
    result = optimize_components(
        mixed,
        shape_regions(),
        domain,
        layout,
        options=ComponentSsoOptions(
            **options, resources=SsoResourcePolicy(maximum_proposal_rows=12)
        ),
        rng=np.random.default_rng(2),
    )
    assert sum(generated) == 12
    assert result.iterations[0].sampler_proposals == 12
    assert result.iterations[0].number_shape_samples_used == 4


def test_shape_allocation_is_admitted_before_complement_generation() -> None:
    """Include already retained sample rows when admitting shape assembly."""
    generator = np.random.default_rng(9)
    initial_state = generator.bit_generator.state
    work = _SamplingWork(SsoResourcePolicy(maximum_trim_rows=4))
    work.retained_rows = 1
    with pytest.raises(OverflowError, match="maximum_trim_rows"):
        sample_component_shapes(
            shape_regions(),
            ComponentLayout(([0], [1]), 2),
            Box([0, 0], [1, 1]),
            ShapeType.ADVANCED,
            generator,
            work=work,
        )
    assert generator.bit_generator.state == initial_state


@pytest.mark.parametrize("mode", ["partial", "configured"])
@pytest.mark.parametrize("operation_cap,bound_cap", [(3, 100), (100, 3), (3, None)])
def test_native_sampling_wrappers_preserve_tighter_proposal_caps(
    mode: str,
    operation_cap: int,
    bound_cap: int | None,
) -> None:
    """Native rejection work cannot exceed the smaller configured or operation allowance."""
    generated = []

    def rejected(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Generate controlled in-box proposals beyond a triangular region."""
        del rng
        rows = box.interpolate(np.full((count, box.dimension), 0.9))
        generated.append(rows)
        return rows

    domain = Box([0, 0], [1, 1])
    region = PlanarRegion(domain, cuts=(PlanarCut([0.5, 0.5], [-1, -1], [1, 1]),))
    options = dict(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=1,
        number_samples=1,
        use_padding=False,
        apply_leanness=LeannessPolicy.NEVER,
        resources=SsoResourcePolicy(maximum_proposal_rows=operation_cap),
    )
    if mode == "partial":
        config = ComponentSsoOptions(
            **options,
            candidate_sampler=partial(
                sample_individual_feasible,
                sampler=rejected,
                maximum_evaluations=bound_cap,
            ),
        )
    else:
        config = sso_stochastic_options(
            "component",
            options,
            candidate_space_sampling_options={
                "sampler": rejected,
                "maximum_evaluations": bound_cap,
            },
        )
    with pytest.raises(RuntimeError, match="sampling limit"):
        optimize_components(
            accepted,
            (region,),
            domain,
            ComponentLayout(([0, 1],), 2),
            options=config,
            rng=np.random.default_rng(2),
        )
    assert sum(len(rows) for rows in generated) == 3


@pytest.mark.parametrize("mode", ["partial", "configured"])
def test_native_sampling_wrapper_preflight_preserves_rng_when_minimum_cannot_fit(mode: str) -> None:
    """Two components need four local rows before any random sampling can start."""
    options = dict(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=1,
        number_samples=2,
        resources=SsoResourcePolicy(maximum_proposal_rows=3),
    )
    if mode == "partial":
        config = ComponentSsoOptions(
            **options,
            candidate_sampler=partial(sample_individual_feasible, maximum_evaluations=100),
        )
    else:
        config = sso_stochastic_options(
            "component",
            options,
            candidate_space_sampling_options={"maximum_evaluations": 100},
        )
    generator = np.random.default_rng(2)
    initial_state = generator.bit_generator.state
    result = optimize_components(
        accepted,
        Box([0, 0], [1, 1]),
        Box([0, 0], [1, 1]),
        ComponentLayout(([0], [1]), 2),
        options=config,
        rng=generator,
    )
    assert not result.iterations
    assert result.termination_reason.value == "work-limit"
    assert generator.bit_generator.state == initial_state


@pytest.mark.parametrize(
    "field,value",
    [
        ("maximum_evaluations", 0),
        ("maximum_evaluations", -1),
        ("maximum_evaluations", False),
        ("maximum_padding", False),
    ],
)
@pytest.mark.parametrize("mode", ["partial", "configured"])
def test_native_sampler_bound_limits_are_validated_before_preflight(
    field: str,
    value: int | bool,
    mode: str,
) -> None:
    """Invalid native limits fail before sampling instead of becoming a work-limit result."""
    domain = Box([0], [1])
    options = dict(
        maximum_exploration_iterations=0, maximum_consolidation_iterations=1, number_samples=1
    )
    if mode == "partial":
        config = ComponentSsoOptions(
            **options,
            candidate_sampler=partial(sample_individual_feasible, **{field: value}),
        )
    else:
        config = sso_stochastic_options(
            "component", options, candidate_space_sampling_options={field: value}
        )
    generator = np.random.default_rng(2)
    initial_state = generator.bit_generator.state
    with pytest.raises(ValueError, match=field):
        optimize_components(
            accepted,
            domain,
            domain,
            ComponentLayout(([0],), 1),
            options=config,
            rng=generator,
        )
    assert generator.bit_generator.state == initial_state


@pytest.mark.parametrize("stage", ["ordinary", "intermediate", "final"])
@pytest.mark.parametrize(
    "statuses,reason",
    [
        (("arithmetic-unavailable",), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("membership-tolerance",), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("work-limit",), SsoTerminationReason.WORK_LIMIT),
        (("work-limit", "arithmetic-unavailable"), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
        (("work-limit", "membership-tolerance"), SsoTerminationReason.GEOMETRY_UNAVAILABLE),
    ],
)
def test_component_geometry_unavailable_preserves_evidence_and_reports_truthfully(
    stage: str,
    statuses: tuple[str, ...],
    reason: SsoTerminationReason,
) -> None:
    """Unavailable proposals retain safe regions and cannot certify convergence or a work limit.

    No trim can complete, so the run uses every scheduled iteration: 3 + 2, or 1 for the
    final-leanness stage. It then reports the incomplete trims instead of the iteration limit.
    """

    @dataclass(frozen=True, slots=True, eq=False)
    class UnavailableRegion(PlanarRegion):
        """Inject a region that cannot represent a requested trimming proposal."""

        failure_status: str = "arithmetic-unavailable"

        def propose_trimming(
            self,
            samples: object,
            remove_index: int,
            is_keep: object,
        ) -> Never:
            """Report arithmetic unavailability through the region's public exception."""
            del samples, remove_index, is_keep
            if self.failure_status == "arithmetic-unavailable":
                raise TrimmingGeometryUnavailableError("controlled proposal arithmetic")
            raise GeometryUnavailableError(
                "controlled proposal certification", status=self.failure_status
            )

    def sampler(
        regions: object, layout: ComponentLayout, count: int, rng: np.random.Generator
    ) -> SamplingResult:
        """Supply two in-box rows with manually controlled requirement classes."""
        del regions, count, rng
        rows = domain.interpolate(np.array([[0.2] * layout.dimension, [0.8] * layout.dimension]))
        return SamplingResult(rows, np.empty((0, layout.dimension)), 2, 1)

    observed = []

    def model(samples: FloatArray) -> DesignEvaluation:
        """Make the second row physically unusable and optionally performance-bad."""
        observed.append(len(samples))
        return DesignEvaluation(
            np.array([[-1.0], [-1.0 if stage == "final" else 1.0]]),
            np.array([[-1.0], [1.0]]),
        )

    def unchanged(
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[PlanarRegion],
        layout: object,
        **kwargs: object,
    ) -> ComponentTrimResult:
        """Retain certified unchanged geometry so only leanness attempts removal."""
        del samples, is_viable, order, layout, kwargs
        return ComponentTrimResult(
            tuple(regions),
            np.ones(len(regions)),
            (None,) * len(regions),
            passes_completed=1,
            search_complete=True,
        )

    lower = np.arange(len(statuses)) * 2.0
    domain = Box(lower, lower + 1.0)
    regions = tuple(
        UnavailableRegion(Box([low], [low + 1.0]), failure_status=status)
        for low, status in zip(lower, statuses, strict=True)
    )
    config = ComponentSsoOptions(
        maximum_exploration_iterations=0 if stage == "final" else 3,
        maximum_consolidation_iterations=1 if stage == "final" else 2,
        fixed_exploration_iterations=False,
        fixed_consolidation_iterations=False,
        exploration_purity=0.5,
        exploration_geometry_tolerance=1.0,
        number_samples=2,
        maximum_function_evaluations=2 if stage == "final" else 100,
        candidate_sampler=sampler,
        use_padding=False,
        use_shape_samples_exploration=False,
        use_shape_samples_consolidation=False,
        apply_leanness={
            "ordinary": LeannessPolicy.NEVER,
            "intermediate": LeannessPolicy.ALWAYS,
            "final": LeannessPolicy.END_ONLY,
        }[stage],
        trimmer=unchanged if stage == "intermediate" else None,
    )
    result = optimize_components(
        model,
        regions,
        domain,
        ComponentLayout(tuple([index] for index in range(len(statuses))), len(statuses)),
        options=config,
        rng=np.random.default_rng(2),
    )
    assert result.termination_reason is reason
    assert len(result.iterations) == (1 if stage == "final" else 5)
    assert sum(observed) == 2 * len(result.iterations)
    assert all(record.trimming_search_complete is False for record in result.iterations)
    assert all(record.trimming_geometry_evidence for record in result.iterations)
    assert result.trimming_geometry_evidence
    assert all(
        not item.complete and item.change is None for item in result.trimming_geometry_evidence
    )
    assert {item.status for item in result.trimming_geometry_evidence} == set(statuses)
    for region in result.candidate_regions:
        assert np.all(region.classify(region.bounds.interpolate([[0.2], [0.8]])).is_inside)


@pytest.mark.parametrize("wrapped", [False, True])
def test_native_compensation_wrappers_use_evaluator_scoring(wrapped: bool) -> None:
    """The selected quadratic objective has its analytic minimum at B=0.8."""

    def model(samples: FloatArray) -> DesignEvaluation:
        """Return two positive quadratic performance deficits."""
        b = samples[:, 1]
        return DesignEvaluation(
            np.column_stack((1 + (b - 0.2) ** 2, 1 + (b - 0.8) ** 2)),
            np.empty((len(samples), 0)),
        )

    def second_column(deficits: FloatArray, weights: FloatArray | None) -> FloatArray:
        """Select the second physical objective without changing requirement signs."""
        del weights
        return deficits[:, 1]

    optimizer = scipy_compensation_optimizer
    if wrapped:
        optimizer = partial(
            partial(scipy_compensation_optimizer, method="SLSQP"),
            scoring=CompensationScoring(),
            noisy_repeats=True,
        )
    evaluated = CompensationEvaluator(
        model,
        [True, False],
        [0, 0],
        [1, 1],
        b_space_initial_design=[0.1],
        use_b_space_center=False,
        use_closest_evaluated=False,
        maximum_optimizations=1,
        skip_optimization_if_feasible=False,
        optimizer=optimizer,
        scoring=CompensationScoring(score_bad=second_column),
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert evaluated.metadata.b_space_optimal[0, 0] == pytest.approx(0.8, abs=1e-6)
    assert evaluated.performance_deficit[0, 1] == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("nested", [False, True])
def test_compensation_attributes_actual_nested_leaf_rows(nested: bool) -> None:
    """Low and high models each submit one leaf row for every compensated A design."""
    leaf_rows = [0, 0]

    def low(samples: FloatArray) -> DesignEvaluation:
        """Record independent low-fidelity work at the leaf boundary."""
        leaf_rows[0] += len(samples)
        return accepted(samples)

    def high(samples: FloatArray) -> DesignEvaluation:
        """Record independent high-fidelity work at the leaf boundary."""
        leaf_rows[1] += len(samples)
        return accepted(samples)

    base = MultiFidelityEvaluator(
        low,
        high,
        lambda evaluation: np.ones(len(evaluation.performance_deficit), dtype=bool),
    )
    if nested:
        base = CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            accept_full_space_sample=True,
            use_b_space_center=False,
            use_closest_evaluated=False,
        )
    output = (
        CompensationEvaluator(
            base,
            [True, False],
            [0, 0],
            [1, 1],
            use_closest_evaluated=False,
        )
        .evaluate(np.array([[0.2], [0.8]]))
        .metadata
    )
    np.testing.assert_array_equal(output.number_of_evaluations, [2, 2])
    assert output.model_work.total_rows == 4
    assert sum(leaf_rows) == output.model_work.total_rows


def test_nested_leaf_work_still_stops_before_global_budget_is_exceeded() -> None:
    """The fourth leaf submission cannot run under a three-row shared allowance."""
    observed = []

    def leaf(samples: FloatArray) -> DesignEvaluation:
        """Record admitted model rows independently of shared budget metadata."""
        observed.append(len(samples))
        return accepted(samples)

    base = MultiFidelityEvaluator(
        leaf,
        leaf,
        lambda evaluation: np.ones(len(evaluation.performance_deficit), dtype=bool),
    )
    evaluator = CompensationEvaluator(
        base,
        [True, False],
        [0, 0],
        [1, 1],
        use_closest_evaluated=False,
        model_work=ModelWorkPolicy(maximum_rows=3),
    )
    with pytest.raises(ModelWorkLimitError):
        evaluator.evaluate(np.array([[0.2], [0.8]]))
    assert sum(observed) == 3


@pytest.mark.parametrize(
    ("lower", "upper", "center"),
    [(1e308, 1.1e308, 1.05e308), (-1.1e308, -1e308, -1.05e308), (-1e308, 1e308, 0.0)],
)
def test_compensation_midpoint_remains_finite_at_extreme_bounds(
    lower: float,
    upper: float,
    center: float,
) -> None:
    """Use a finite affine midpoint even when naive bound sums or spans overflow."""
    result = CompensationEvaluator(
        accepted,
        [True, False],
        [0, lower],
        [1, upper],
        use_closest_evaluated=False,
        save_b_space_optimal=True,
    ).evaluate(np.array([[0.5]]))
    assert result.metadata.b_space_optimal[0, 0] == pytest.approx(center, rel=1e-14, abs=1e-12)


def test_compensation_path_has_unit_separation_for_finite_extreme_a_coordinates() -> None:
    """Two domain endpoints remain one unit apart after stable normalization."""
    result = CompensationEvaluator(
        accepted,
        [True, False],
        [-1e308, 0],
        [1e308, 1],
        use_closest_evaluated=False,
        save_a_space_path_distance=True,
    ).evaluate(np.array([[-1e308], [1e308]]))
    np.testing.assert_allclose(result.metadata.a_space_path_distance, [0.0, 1.0], atol=1e-12)


def test_generic_stream_delivers_completed_cases_with_matched_random_starts() -> None:
    """Advancement executes one case with matched random number generator (RNG) starts.

    Equivalent controlled cases receive identical initial generator states.
    """
    executed = []

    def runner(*, evaluator: object, rng: np.random.Generator, scale: float) -> FloatArray:
        """Record execution and expose controlled random outputs for comparison."""
        del evaluator
        executed.append(scale)
        return scale * rng.uniform(size=3)

    cases = (BatchCase("first", "", {}), BatchCase("second", "first", {}))
    stream = iter_batch(cases, runner, fixed_options={"scale": 2.0}, seed=6)
    assert not executed
    first = next(stream)
    assert len(executed) == 1
    second = next(stream)
    np.testing.assert_allclose(first.result, second.result, atol=1e-12)
    stream.close()
    aggregate = run_batch(cases, runner, fixed_options={"scale": 2.0}, seed=6)
    np.testing.assert_allclose(aggregate.runs[0].result, first.result, atol=1e-12)


@pytest.mark.parametrize("component", [False, True])
def test_typed_stream_preserves_aggregate_results_and_explicit_trace_retention(
    component: bool,
) -> None:
    """Discarding traces preserves metrics and final geometry under matched RNG starts."""
    cases = (BatchCase("first", "", {}), BatchCase("second", "first", {}))
    domain = Box([0], [1])
    layout = ComponentLayout(([0],), 1) if component else None
    options = {
        "maximum_exploration_iterations": 1,
        "maximum_consolidation_iterations": 0,
        "number_samples": 2,
        "apply_leanness": LeannessPolicy.NEVER,
        "save_evaluated_samples": True,
    }
    if component:
        options.update(use_padding=False, use_shape_samples_exploration=False)
    kwargs = dict(component_layout=layout, fixed_options=options, seed=6)
    aggregate = batch_sso_stochastic_analysis(
        cases, AcceptedEvaluator(), domain, [0], [1], **kwargs
    )
    complete = tuple(
        iter_batch_sso_stochastic_analysis(
            cases,
            AcceptedEvaluator(),
            domain,
            [0],
            [1],
            **kwargs,
        )
    )
    summaries = tuple(
        iter_batch_sso_stochastic_analysis(
            cases,
            AcceptedEvaluator(),
            domain,
            [0],
            [1],
            retain_optimization_results=False,
            **kwargs,
        )
    )
    for index, (full, summary) in enumerate(zip(complete, summaries, strict=True)):
        assert full.optimization_result is not None
        assert summary.optimization_result is None
        assert aggregate.optimization_results[index].iterations
        np.testing.assert_allclose(full.metrics.purity, summary.metrics.purity, atol=1e-12)
        np.testing.assert_allclose(full.metrics.purity, aggregate.metrics[index].purity, atol=1e-12)
        full_box = full.solution_space[0].bounds if component else full.solution_space
        summary_box = summary.solution_space[0].bounds if component else summary.solution_space
        aggregate_box = (
            aggregate.solution_spaces[index][0].bounds
            if component
            else aggregate.solution_spaces[index]
        )
        np.testing.assert_allclose(full_box.lower, summary_box.lower, atol=1e-12)
        np.testing.assert_allclose(full_box.upper, summary_box.upper, atol=1e-12)
        np.testing.assert_allclose(full_box.upper, aggregate_box.upper, atol=1e-12)
    first_samples = complete[0].optimization_result.iterations[0].evaluated_samples
    second_samples = complete[1].optimization_result.iterations[0].evaluated_samples
    np.testing.assert_allclose(first_samples, second_samples, atol=1e-12)


def test_typed_stream_preflights_all_options_before_first_factory() -> None:
    """An invalid later case prevents all model and factory work."""
    created = []

    def factory(case: BatchCase) -> AcceptedEvaluator:
        """Record factory execution if preflight incorrectly permits it."""
        created.append(case.id)
        return AcceptedEvaluator()

    stream = iter_batch_sso_stochastic_analysis(
        (BatchCase("first", "", {}), BatchCase("invalid", "first", {"unknown_option": 1})),
        AcceptedEvaluator(),
        Box([0], [1]),
        [0],
        [1],
        evaluator_factory=factory,
        seed=6,
    )
    with pytest.raises(ValueError, match="unknown_option") as caught:
        next(stream)
    assert not created
    assert any("invalid" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("stage", ["factory", "optimizer", "postprocessor"])
@pytest.mark.parametrize("component", [False, True])
def test_typed_batch_execution_errors_keep_original_exception_and_case_context(
    stage: str,
    component: bool,
) -> None:
    """Identify the failing case at every typed execution boundary without replacing its error."""
    error = RuntimeError("controlled collaborator failure")

    def fail(*args: object, **kwargs: object) -> Never:
        """Raise the owned sentinel error from a selected injected collaborator."""
        del args, kwargs
        raise error

    kwargs = {
        "fixed_options": {
            "maximum_exploration_iterations": 0,
            "maximum_consolidation_iterations": 0,
        },
        "component_layout": ComponentLayout(([0],), 1) if component else None,
    }
    if stage == "factory":
        kwargs["evaluator_factory"] = fail
    else:
        kwargs[f"{'component' if component else 'box'}_{stage}"] = fail
    with pytest.raises(RuntimeError) as caught:
        batch_sso_stochastic_analysis(
            (BatchCase("variant", "", {}),),
            AcceptedEvaluator(),
            Box([0], [1]),
            [0],
            [1],
            **kwargs,
        )
    assert caught.value is error
    assert any("variant" in note for note in error.__notes__)


def test_generic_stream_retains_completed_output_before_later_failure() -> None:
    """The first result remains available when the second runner fails."""
    error = RuntimeError("controlled runner failure")

    def runner(*, evaluator: object, rng: np.random.Generator, fail: bool) -> int:
        """Produce an analytic result or fail under case options."""
        del evaluator, rng
        if fail:
            raise error
        return 4

    stream = iter_batch(
        (BatchCase("first", "", {"fail": False}), BatchCase("variant", "first", {"fail": True})),
        runner,
        seed=6,
    )
    first = next(stream)
    assert first.result == 4
    with pytest.raises(RuntimeError) as caught:
        next(stream)
    assert caught.value is error
    assert any("variant" in note for note in error.__notes__)


@pytest.mark.parametrize("case", ["trim", "rollback", "satisfied-purity"])
def test_component_progress_measure_matches_the_accepted_iteration_state(
    case: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Progress reports the accepted trimmed measure, or the prior measure when no trim occurs.

    The unit interval has measure one. A controlled cut retains [0, 0.4], with measure 0.4.
    Adaptive exploration rolls back low-purity samples.
    Satisfied consolidation purity skips trimming.
    Both cases retain the prior interval instead.
    """
    domain = Box([0.0], [1.0])

    def sampler(
        regions: Sequence[object], layout: ComponentLayout, count: int, rng: np.random.Generator
    ) -> SamplingResult:
        """Return one retained point and one rejected point inside the input interval."""
        del regions, layout, count, rng
        return SamplingResult(np.array([[0.2], [0.8]]), np.empty((0, 1)), 2, 1)

    def evaluate(points: np.ndarray) -> DesignEvaluation:
        """Return mixed labels for trimming/rollback, or satisfied labels for the no-trim case."""
        deficit = -np.ones((len(points), 1)) if case == "satisfied-purity" else points - 0.5
        return DesignEvaluation(deficit, np.empty((len(points), 0)))

    def trimmer(
        samples: object,
        viable: object,
        order: object,
        regions: Sequence[object],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return a substantial controlled interval reduction with matching geometric measure."""
        del samples, viable, order, regions, layout, options
        return ComponentTrimResult(
            (BoundingBoxRegion(domain, Box([0.0], [0.4])),), np.array([0.4]), (None,)
        )

    with caplog.at_level(logging.INFO, logger="designopt.sso.component"):
        result = optimize_components(
            evaluate,
            domain,
            domain,
            ComponentLayout((np.array([0]),), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=0 if case == "satisfied-purity" else 1,
                maximum_consolidation_iterations=1 if case == "satisfied-purity" else 0,
                number_samples=2,
                growth_rate=0.0,
                adaptive_growth=case == "rollback",
                minimum_purity_reset=0.75 if case == "rollback" else 0.0,
                candidate_factories=BoundingBoxRegion,
                candidate_sampler=sampler,
                trimmer=trimmer,
                use_shape_samples_exploration=False,
                use_shape_samples_consolidation=False,
                apply_leanness=LeannessPolicy.NEVER,
                logging_level="info",
            ),
        )
    measures = [
        float(match.group(1))
        for record in caplog.records
        if record.name == "designopt.sso.component" and record.levelno == logging.INFO
        if (match := re.search(r"\bmeasure=([-+0-9.eE]+)", record.getMessage()))
    ]
    assert measures, "component progress must include its semantic numeric measure"
    expected = 0.4 if case == "trim" else 1.0
    record = result.iterations[0]
    assert record.measure_after_trim == pytest.approx(expected, abs=1e-12)
    assert result.candidate_regions[0].measure == pytest.approx(expected, abs=1e-12)
    # Progress uses six significant digits; allow its documented display precision.
    np.testing.assert_allclose(measures, record.measure_after_trim, rtol=1e-6, atol=1e-6)
