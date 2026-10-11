"""Test analytic region geometry, family witnesses, and scoped work limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import pickle
from collections.abc import Sequence

import numpy as np
import pytest

from designopt.core.resources import ResourceBudgetPolicy
from designopt.sso import Box, ComponentSsoOptions
from designopt.sso._component_regions import _initial_component_regions
from designopt.sso.family import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CliqueSearchOptions,
    CommonDesignOptions,
    CommonDesignResult,
    ConstraintPenaltyPolicy,
    FamilyRegionQuery,
    RandomGroupingOptions,
    assignment_schemes_from_commonality,
    box_commonality,
    clique_compatible_groups,
    exhaustive_score_compatible_groups,
    find_common_design,
    genetic_assignment_metaheuristic,
    interval_commonality,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    random_compatible_groups,
    scipy_bounded_optimizer,
    worst_incompatible_score_groups,
)
from designopt.sso.regions import (
    AnalyticalRegion,
    BoundingBoxRegion,
    ComponentLayout,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    GeometryWorkPolicy,
    PlanarCut,
    PlanarRegion,
    RegionDefinition,
    RegionQuery,
    geometry_change,
    geometry_is_subset,
    geometry_key,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)
from designopt.sso.regions.corner import _detailed_corner_prune
from designopt.sso.regions.geometry import validate_geometry_comparable
from designopt.sso.regions.planar import prune_planar_cuts
from designopt.sso.regions.trimming import corner_removal_candidates, planar_trimming_candidates


def test_default_corner_cadence_preserves_empty_geometry() -> None:
    """Opposing open orthants covering the interval remain excluded after pruning."""
    cuts = (CornerCut([0.6], [False]), CornerCut([0.4], [True]))
    region = CornerRemovalRegion(Box([0], [1])).generated([[0], [1]], cuts)
    for _ in range(10):
        region = region.updated(())
    assert not np.any(region.classify([[0], [0.4], [0.5], [0.6], [1]]).is_inside)
    assert region.measure == pytest.approx(0, abs=1e-12)


def test_corner_proof_preserves_opposing_cuts_and_budgeted_boundary() -> None:
    """A finite proof cannot delete either side of a retained singleton."""
    bounds = Box([0], [1])
    cuts = (CornerCut([0.5], [False]), CornerCut([0.5], [True]))
    for cap in (1, 100):
        reduced = _detailed_corner_prune(
            cuts, bounds, np.empty((0, 1)), use_only_anchors=True, batch_size=2, maximum_cells=cap
        )
        region = CornerRemovalRegion(bounds, reduced)
        np.testing.assert_array_equal(
            region.classify([[0.25], [0.5], [0.75]]).is_inside, [False, True, False]
        )


def test_corner_geometry_distinguishes_boundary_sets_from_empty_sets() -> None:
    """Canonical comparisons account for geometry without occupied cell interiors."""
    bounds = Box([0], [1])
    point = CornerRemovalRegion(bounds, (CornerCut([0.5], [False]), CornerCut([0.5], [True])))
    empty = CornerRemovalRegion(bounds, (CornerCut([0.6], [False]), CornerCut([0.4], [True])))
    assert geometry_key(point) != geometry_key(empty)
    assert geometry_change(point, empty) > 0
    assert not geometry_is_subset(point, empty)


@pytest.mark.parametrize("factor", [1e-200, 1.0, 1e200])
def test_planar_pruning_preserves_rescaled_half_space(factor: float) -> None:
    """Any finite nonzero normal represents the same analytic half-space."""
    bounds = Box([0, 0], [1, 1])
    cut = PlanarCut([0.5, 0], [factor, 0], [1, 1])
    reduced = prune_planar_cuts([cut], bounds)
    assert len(reduced) > 0
    unit = reduced[0].inward_normal / np.max(np.abs(reduced[0].inward_normal))
    labels = np.array([[0.25, 0.5], [0.5, 0.5], [0.75, 0.5]]) @ unit >= reduced[0].anchor @ unit
    np.testing.assert_array_equal(labels, [False, True, True])


@pytest.mark.parametrize("normal, scale", [(1e-200, 1e200), (1e200, 1e-200)])
def test_extreme_cut_ratios_keep_a_finite_geometric_direction(normal: float, scale: float) -> None:
    """An unrepresentable absolute ratio still retains its analytic half-space."""
    bounds = Box([0], [1])
    cut = PlanarCut([0.5], [normal], [scale])
    reduced = prune_planar_cuts([cut], bounds)
    region = PlanarRegion(bounds, reduced)
    np.testing.assert_array_equal(
        region.classify([[0.25], [0.5], [0.75]]).is_inside, [False, True, True]
    )


@pytest.mark.parametrize("kind", ["planar", "corner"])
def test_cut_collections_are_independent_geometry_snapshots(kind: str) -> None:
    """Changing the caller list cannot alter membership or a cached envelope."""
    bounds = Box([0], [1])
    if kind == "planar":
        cuts = [PlanarCut([0.5], [1], [1])]
        region = PlanarRegion(bounds, cuts)
        new = PlanarCut([0.9], [1], [1])
    else:
        cuts = [CornerCut([0.5], [False])]
        region = CornerRemovalRegion(bounds, cuts)
        new = CornerCut([0.9], [False])
    _ = region.sampling_box
    cuts.append(new)
    assert region.classify([[0.75]]).is_inside[0]
    assert pickle.loads(pickle.dumps(region)).classify([[0.75]]).is_inside[0]


@pytest.mark.parametrize("labels", [[np.nan, 1], [2, 1], ["yes", "no"], [1 + 0j, 0j]])
@pytest.mark.parametrize("region_type", [BoundingBoxRegion, ConvexHullRegion])
def test_fitting_rejects_corrupt_raw_labels(labels: object, region_type: type) -> None:
    """Public fits reject invalid labels before Boolean conversion."""
    with pytest.raises(ValueError, match="is_inside"):
        region_type.fit(Box([0], [1]), [[0], [1]], labels)


@pytest.mark.parametrize("region_type", [PlanarRegion, CornerRemovalRegion])
def test_update_rejects_corrupt_labels_even_when_geometry_owns_membership(
    region_type: type,
) -> None:
    """Cut regions validate supplied labels before deriving geometric membership."""
    with pytest.raises(ValueError, match="is_inside"):
        region_type(Box([0], [1])).update_candidate_space([[0], [1]], [np.nan, 1])


def test_box_fit_rejects_inside_evidence_outside_declared_domain() -> None:
    """An outer-domain row cannot survive as an active inside design."""
    with pytest.raises(ValueError, match="inside"):
        BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5]], [1, 1])
    region = BoundingBoxRegion.fit(Box([0], [1]), [[-1], [0.5], [0.75]], [0, 1, 1])
    np.testing.assert_allclose(region.active_design, [[0.5], [0.75]], atol=1e-12)


@pytest.mark.parametrize("entry", [interval_commonality, box_commonality])
def test_box_patterns_reject_complex_and_nonbinary_values(entry: object) -> None:
    """Both interval and multidimensional commonality validate raw binary patterns."""
    boxes = np.array([[0, 0], [1, 1]])
    if entry is box_commonality:
        boxes = boxes[:, None, :]
    for pattern in ([[2, 1]], [[np.nan, 1]], [[1 + 0j, 0j]]):
        with pytest.raises(ValueError, match="patterns"):
            entry(boxes, patterns=np.asarray(pattern))


@pytest.mark.parametrize("vectorized", [False, True])
def test_away_corner_proposals_honor_owned_byte_limit(vectorized: bool) -> None:
    """Away and all modes enforce work limits before allocating distance arrays."""
    samples = np.array([[0, 0], [1, 1], [0.75, 0.75]])
    with pytest.raises(ValueError, match="maximum_work_bytes"):
        corner_removal_candidates(
            samples,
            0,
            [0, 1, 1],
            corners_to_test="away",
            maximum_work_bytes=1,
            use_vectorized_operations=vectorized,
        )
    masks, cuts = corner_removal_candidates(
        samples,
        0,
        [0, 1, 1],
        corners_to_test="away",
        maximum_work_bytes=10_000,
        use_vectorized_operations=vectorized,
    )
    assert masks[0, 0] and not np.any(masks[1:])
    assert cuts


def test_planar_proposals_expose_a_preflight_work_budget() -> None:
    """A caller can bound proposal column work without replacing the generator."""
    with pytest.raises(ValueError, match="maximum_candidates"):
        planar_trimming_candidates([[0], [0.5], [1]], 0, [0, 1, 1], maximum_candidates=1)
    masks, _ = planar_trimming_candidates(
        [[0], [0.5], [1]], 0, [0, 1, 1], maximum_work_bytes=10_000
    )
    assert np.all(masks[0]) and not np.any(masks[1:])


def _family_fixture() -> list[BoundingBoxRegion]:
    """Return one low interval and two overlapping high intervals in variant order."""
    domain = Box([0], [1])
    return [
        BoundingBoxRegion(domain, Box([0], [0.2])),
        BoundingBoxRegion(domain, Box([0.6], [1])),
        BoundingBoxRegion(domain, Box([0.7], [1])),
    ]


def _intersection_finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
    """Certify interval witnesses using their literal effective box intersection."""
    lower = max(region.sampling_box.lower[0] for region in regions)
    upper = min(region.sampling_box.upper[0] for region in regions)
    if lower > upper:
        return CommonDesignResult(False, None, np.inf, 0)
    return CommonDesignResult(True, np.array([(lower + upper) / 2]), -1, 1)


@pytest.mark.parametrize(
    "group",
    [
        clique_compatible_groups,
        exhaustive_score_compatible_groups,
        worst_incompatible_score_groups,
        random_compatible_groups,
    ],
)
def test_canonical_group_labels_keep_witnesses_with_their_variants(group: object) -> None:
    """Group discovery order may differ from variant-first canonical label order."""
    regions = _family_fixture()
    if group is random_compatible_groups:
        result = group(
            regions,
            options=RandomGroupingOptions(number_samples=3),
            sampler=lambda low, high, n, rng: np.array([[0.1], [0.8], [0.85]]),
        )
    else:
        result = group(regions, common_design_finder=_intersection_finder)
    assert result.complete
    for variant, label in enumerate(result.assignment.groups):
        witness = result.designs[label]
        assert regions[variant].classify(witness[None, :]).is_inside[0]
        lower, upper = result.bounds[label]
        assert lower[0] <= witness[0] <= upper[0]


def test_family_and_region_query_protocols_accept_concrete_boxes() -> None:
    """Built-in regions satisfy the documented shared membership query input and result rules."""
    region = _family_fixture()[0]
    assert isinstance(region, RegionQuery)
    assert not isinstance(region, FamilyRegionQuery)
    assert find_common_design(
        [region],
        known_designs=[[0.1]],
        check_existing_samples=False,
        check_score_optimization=False,
    ).feasible


def test_clique_search_caps_actual_finder_work_and_reports_unresolved_variants() -> None:
    """A partial cover never fabricates witnesses for work that was not performed."""
    observed: list[int] = []

    def finder(regions: Sequence[RegionQuery]) -> CommonDesignResult:
        """Record actual configured function searches while supplying valid interval evidence."""
        observed.append(len(regions))
        return _intersection_finder(regions)

    result = clique_compatible_groups(
        _family_fixture(),
        common_design_finder=finder,
        options=CliqueSearchOptions(maximum_common_design_evaluations=1),
    )
    assert len(observed) <= 1
    assert not result.complete
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "common-design-budget-exhausted"
    assert result.work_plan.pair_searches == 3


def test_clique_cancellation_returns_a_truthful_empty_cover() -> None:
    """Cancellation before any search leaves all supplied variants unresolved."""
    result = clique_compatible_groups(
        _family_fixture(), options=CliqueSearchOptions(cancellation=lambda: True)
    )
    assert not result.complete and not result.assignment.groups
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "cancelled"


def test_random_grouping_reports_a_partial_cover_when_classification_work_is_capped() -> None:
    """Random grouping counts row-region cells before the requested batch."""
    result = random_compatible_groups(
        _family_fixture(),
        options=RandomGroupingOptions(number_samples=2, maximum_classification_cells=5),
    )
    assert not result.complete
    assert result.diagnostics.design_point_evaluations <= 5
    assert set(result.unresolved_variants) == {0, 1, 2}
    assert result.termination_reason == "classification-budget-exhausted"


def test_sparse_commonality_prunes_before_bell_materialization() -> None:
    """A singleton-only eight-variant restriction emits its one analytic scheme."""
    schemes = assignment_schemes_from_commonality(
        np.eye(8, dtype=bool), maximum_schemes=1, maximum_states=20
    )
    assert schemes == (AssignmentScheme((0, 1, 2, 3, 4, 5, 6, 7)),)
    with pytest.raises(OverflowError, match="states"):
        assignment_schemes_from_commonality(
            np.eye(8, dtype=bool), maximum_schemes=1, maximum_states=1
        )


@pytest.mark.parametrize("bounds", [[0.5], [True], [np.nan], [2**63]])
def test_genetic_bounds_reject_nonintegral_or_out_of_range_inputs(bounds: object) -> None:
    """Integer bounds are validated without truncation or Boolean coercion."""
    with pytest.raises(ValueError, match="lower_bounds"):
        genetic_assignment_metaheuristic(
            lambda x: 0, bounds, [2], options=AssignmentGeneticOptions(generations=1)
        )


def test_genetic_search_handles_the_inclusive_int64_maximum() -> None:
    """Sampling an upper int64 endpoint does not overflow an upper-plus-one bound."""
    maximum = np.iinfo(np.int64).max
    result = genetic_assignment_metaheuristic(
        lambda x: float(maximum - x[0]),
        [maximum - 1],
        [maximum],
        options=AssignmentGeneticOptions(generations=1),
        rng=np.random.default_rng(4),
    )
    assert result.assignment_values[0] == maximum


def test_genetic_records_restore_immutable_array_snapshots_after_pickle() -> None:
    """Trace and assignment values own their evidence before and after restoration."""
    population = np.array([[0], [1]])
    output = AssignmentGeneticOutput(
        1, 2, 0, np.array([0.0]), population, np.array([1.0, 0.0]), "maximum-generations"
    )
    values = np.array([1])
    result = AssignmentMetaheuristicResult(values, output)
    population[:] = 9
    values[:] = 9
    restored = pickle.loads(pickle.dumps(result))
    np.testing.assert_array_equal(restored.assignment_values, [1])
    np.testing.assert_array_equal(restored.output.final_population, [[0], [1]])
    with pytest.raises(ValueError):
        restored.output.final_costs[0] = 9
    with pytest.raises(ValueError):
        restored.assignment_values[0] = 9


@pytest.mark.parametrize("family", ["box", "component"])
def test_default_family_optimizer_accepts_scoped_slsqp_settings(family: str) -> None:
    """Box and component paths solve a bounded quadratic with optimum at one quarter.

    Sequential least squares programming (SLSQP) receives the selected finite-difference
    Jacobian rule, accuracy target, and thirty-iteration cap.
    """
    kwargs = dict(
        assignment_schemes=[AssignmentScheme((0,))],
        optimizer_options={"options": {"maxiter": 30, "ftol": 1e-10}, "jacobian": "3-point"},
    )

    def cost(x: np.ndarray, a: AssignmentScheme) -> float:
        """Return a bounded quadratic with analytic optimum at one quarter."""
        return float((x[0] - 0.25) ** 2)

    if family == "box":
        result = optimize_box_product_family_exhaustive(
            cost,
            np.array([[[0]], [[1]]]),
            assignment_schemes_by_component=[kwargs["assignment_schemes"]],
            optimizer_options=kwargs["optimizer_options"],
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost, [BoundingBoxRegion(Box([0], [1]))], **kwargs
        )
    assert result.best.optimization.cost == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(result.best.optimization.design, [0.25], atol=1e-4)


def test_slsqp_adapter_validates_controls_and_enforces_an_iteration_cap() -> None:
    """Unknown solver settings fail clearly and an explicit iteration cap is honored.

    Sequential least squares programming (SLSQP) must stop after at most one solver iteration.
    """
    with pytest.raises(ValueError, match="unsupported"):
        scipy_bounded_optimizer(lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"unknown": 3})
    result = scipy_bounded_optimizer(
        lambda x: x[0] ** 2, [0.5], [0], [1], None, options={"maxiter": 1}
    )
    assert result.output.nit <= 1


@pytest.mark.parametrize("family", ["box", "component"])
def test_family_tuple_constraints_share_inequality_and_equality_semantics(family: str) -> None:
    """Both family workflows solve the same equality-constrained quadratic."""
    kwargs = dict(
        constraint_function=lambda x: (np.array([-1.0]), np.array([x[0] - 0.75])),
        optimizer_options={"options": {"maxiter": 50, "ftol": 1e-10}},
    )
    if family == "box":
        result = optimize_box_product_family_exhaustive(
            lambda x, a: float(x[0] ** 2),
            np.array([[[0]], [[1]]]),
            assignment_schemes_by_component=[[AssignmentScheme((0,))]],
            **kwargs,
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            lambda x, a: float(x[0] ** 2),
            [BoundingBoxRegion(Box([0], [1]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0], [1])],
            **kwargs,
        )
    assert result.best.optimization.design is not None
    np.testing.assert_allclose(result.best.optimization.design, [0.75], atol=3e-8)


def test_scaled_constraints_share_the_explicit_penalty_normalization() -> None:
    """Equivalent scaled inequalities converge to feasible points near x=0.5."""
    for scale in (1.0, 1e-5):
        settings = CommonDesignOptions(
            score_function=lambda x: x[:, 0] - 1,
            constraint_function=lambda x, scale=scale: np.array([scale * (0.5 - x[0])]),
            constraint_penalty=ConstraintPenaltyPolicy(normalization=scale),
            maximum_iterations=20,
            rng=np.random.default_rng(13),
        )
        result = settings.bind()([AnalyticalRegion(Box([0], [1]))])
        assert result.feasible
        assert result.score == pytest.approx(-0.5, abs=0.002)


def test_hull_membership_tolerance_is_retained_and_outer_bounds_stay_hard() -> None:
    """A chosen facet tolerance accepts nearby hull points inside the outer domain."""
    points = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    region = ConvexHullRegion.fit(
        Box([0, 0], [1, 1]), points, [1, 1, 1, 1], classification_tolerance=0.01
    )
    probes = [[0.5, 0.5], [0.8, 0.5], [0.805, 0.5], [0.82, 0.5], [1.001, 0.5]]
    np.testing.assert_array_equal(
        region.classify(probes).is_inside, [True, True, True, False, False]
    )
    assert region.classify(probes).score[2] <= 0
    assert region.generated(points).classify([[0.805, 0.5]]).is_inside[0]
    assert region.expanded(0).classify([[0.805, 0.5]]).is_inside[0]


def test_shared_geometry_policy_controls_key_distance_and_containment() -> None:
    """Every built-in comparison uses the caller's scoped proof capacity."""
    region = CornerRemovalRegion(Box([0, 0], [1, 1]), (CornerCut([0.5, 0.5], [True, True]),))
    for operation in (
        lambda: geometry_key(region, policy=GeometryWorkPolicy(1)),
        lambda: geometry_change(region, region, policy=GeometryWorkPolicy(1)),
        lambda: geometry_is_subset(region, region, policy=GeometryWorkPolicy(1)),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    policy = GeometryWorkPolicy(100)
    assert geometry_change(region, region, policy=policy) == pytest.approx(0, abs=1e-12)
    assert geometry_is_subset(region, region, policy=policy)


@pytest.mark.parametrize("value", [(0.3, 0.4), [0.3, 0.4], np.array([0.3, 0.4])])
def test_numeric_component_initial_tuples_use_the_box_contract(value: object) -> None:
    """Equivalent tuple, list and ndarray point forms initialize the same geometry."""
    regions, _ = _initial_component_regions(
        value, Box([0, 0], [1, 1]), ComponentLayout((np.array([0, 1]),), 2), ComponentSsoOptions()
    )
    np.testing.assert_allclose(
        regions[0].sampling_box.as_array(), [[0.3, 0.4], [0.3, 0.4]], atol=1e-12
    )


@pytest.mark.parametrize("sample", [sample_individual_feasible, sample_set_hit_and_run])
def test_empty_sampling_validates_component_width_and_options(sample: object) -> None:
    """Zero requested rows retain their column layout and validation without invoking a sampler."""
    layout = ComponentLayout((np.array([0, 1]),), 2)
    with pytest.raises(ValueError, match="dimension"):
        sample([BoundingBoxRegion(Box([0], [1]))], layout, 0, np.random.default_rng(1))
    with pytest.raises(TypeError, match="options"):
        sample(
            [BoundingBoxRegion(Box([0, 0], [1, 1]))],
            layout,
            0,
            np.random.default_rng(1),
            sampling_method_options={1: 2},
        )
    result = sample([BoundingBoxRegion(Box([0, 0], [1, 1]))], layout, 0, np.random.default_rng(1))
    assert result.samples.shape == (0, 2)
    assert result.attempted_count == 0
    assert result.work_plan.maximum_generated_rows == 0


def test_sampling_resource_policy_caps_actual_proposals_and_cancels() -> None:
    """Sampling settings limit generated rows before a supplied function performs work."""
    region = BoundingBoxRegion(Box([0], [1]))
    layout = ComponentLayout((np.array([0]),), 1)
    policy = ResourceBudgetPolicy(maximum_evaluations=2)
    with pytest.raises(RuntimeError, match="sampling limit"):
        sample_all_feasible(
            [region], layout, 3, np.random.default_rng(1), resource_policy=policy, maximum_padding=0
        )
    with pytest.raises(RuntimeError, match="cancelled"):
        sample_all_feasible(
            [region], layout, 1, np.random.default_rng(1), cancellation=lambda: True
        )
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sample_all_feasible(
            [region],
            layout,
            1,
            np.random.default_rng(1),
            maximum_padding=0,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=16),
        )


def test_region_equality_uses_exact_sample_shape_and_content() -> None:
    """Ordinary snapshot equality remains exact rather than numerically approximate."""
    first = RegionDefinition([[0.2], [0.8]], [1, 1])
    assert first == RegionDefinition(np.array([[0.2], [0.8]]), [True, True])
    assert first != RegionDefinition([[0.2], [0.800000000001]], [1, 1])


def test_hull_pickle_retains_independent_read_only_geometry() -> None:
    """Hull vertices and facets remain independent copies after saving and restoring the region."""
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    region = ConvexHullRegion.fit(Box([0, 0], [1, 1]), points, [1, 1, 1, 1])
    points[:] = 0.5
    restored = pickle.loads(pickle.dumps(region))
    np.testing.assert_array_equal(restored.classify([[0.1, 0.9], [1.1, 0.5]]).is_inside, [1, 0])
    with pytest.raises(ValueError):
        restored.vertices[0, 0] = 0.5
    with pytest.raises(ValueError):
        restored.equations[0, 0] = 0.5


def test_common_design_score_budget_returns_a_search_miss_without_a_certificate() -> None:
    """Default optimization cannot exceed the total controlled score-row allowance."""
    result = find_common_design(
        [BoundingBoxRegion(Box([0], [1]))],
        score_function=lambda points: np.ones(points.shape[0]),
        maximum_evaluations=3,
        rng=np.random.default_rng(7),
    )
    assert result.evaluations == 3
    assert result.search_miss
    assert not result.certified_infeasible
    assert result.reason == "maximum-evaluations"


def test_common_design_budget_retains_a_verified_feasible_incumbent() -> None:
    """A bounded caller-supplied search preserves its feasible evaluated witness."""

    def optimizer(objective: object, *args: object, **kwargs: object) -> object:
        """Evaluate a feasible point before requesting another score row."""
        objective(np.array([0.75]))
        objective(np.array([0.25]))
        raise AssertionError("bounded objective must stop before the second score")

    result = CommonDesignOptions(
        score_function=lambda points: points[:, 0] - 1,
        constraint_function=lambda point: np.array([0.5 - point[0]]),
        score_optimizer=optimizer,
        maximum_evaluations=1,
    ).bind()([BoundingBoxRegion(Box([0], [1]))])
    assert result.feasible
    assert result.evaluations == 1
    np.testing.assert_allclose(result.design, [0.75], atol=1e-12)


def test_common_design_cancellation_stops_before_scoring_known_rows() -> None:
    """Cancellation returns an unresolved result even when known rows are supplied."""
    result = CommonDesignOptions(
        known_designs=np.array([[0.5]]),
        cancellation=lambda: True,
    ).bind()([BoundingBoxRegion(Box([0], [1]))])
    assert result.search_miss
    assert result.evaluations == 0
    assert result.design is None
    assert result.reason == "cancelled"


def test_custom_geometry_capability_receives_the_effective_override() -> None:
    """Typed custom proofs honor a direct cap override through the shared policy."""

    class Geometry:
        """Minimal custom bounded-comparison controlled test example with a three-cell proof."""

        bounds = Box([0], [1])

        def geometry_key(self, *, policy: GeometryWorkPolicy) -> tuple[float, ...]:
            """Return canonical endpoints only if the proof fits the scoped cap."""
            if policy.maximum_cells < 3:
                raise ValueError("maximum_cells")
            return (0.0, 1.0)

        def geometry_change(self, other: object, *, policy: GeometryWorkPolicy) -> float:
            """Use the same bounded proof to establish unchanged geometry."""
            self.geometry_key(policy=policy)
            return 0.0

        def is_geometry_subset_of(self, other: object, *, policy: GeometryWorkPolicy) -> bool:
            """Use the same bounded proof to establish containment."""
            self.geometry_key(policy=policy)
            return True

    region = Geometry()
    validate_geometry_comparable(region)
    for operation in (
        lambda: geometry_key(region, maximum_cells=2),
        lambda: geometry_change(region, region, maximum_cells=2),
        lambda: geometry_is_subset(region, region, maximum_cells=2),
    ):
        with pytest.raises(ValueError, match="maximum_cells"):
            operation()
    assert geometry_is_subset(region, region, maximum_cells=3)
    with pytest.raises(TypeError, match="GeometryComparable"):
        validate_geometry_comparable(AnalyticalRegion(Box([0], [1])))


def test_mixed_numeric_and_region_initialization_is_rejected() -> None:
    """A mixed sequence fails at initialization before region evaluation."""
    with pytest.raises(ValueError, match="mixed"):
        _initial_component_regions(
            (BoundingBoxRegion(Box([0], [1])), 0.5),
            Box([0], [1]),
            ComponentLayout((np.array([0]),), 1),
            ComponentSsoOptions(),
        )


def test_hit_and_run_generated_direction_budget_and_cancellation_are_enforced() -> None:
    """Seeded chains respect the total generated-row cap and cooperative stop."""
    region = BoundingBoxRegion.fit(Box([0], [1]), [[0.5]], [1])
    layout = ComponentLayout((np.array([0]),), 1)
    with pytest.raises(RuntimeError, match="evaluation budget"):
        sample_set_hit_and_run(
            [region],
            layout,
            1,
            np.random.default_rng(1),
            number_chains=2,
            steps_per_sample=1,
            resource_policy=ResourceBudgetPolicy(maximum_evaluations=1),
        )
    with pytest.raises(RuntimeError, match="cancelled"):
        sample_set_hit_and_run(
            [region],
            layout,
            1,
            np.random.default_rng(1),
            cancellation=lambda: True,
        )
    with pytest.raises(TypeError, match="resource_policy"):
        sample_set_hit_and_run([region], layout, 0, np.random.default_rng(1), resource_policy=1)
