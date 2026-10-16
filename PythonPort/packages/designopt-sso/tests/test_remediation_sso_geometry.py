"""Test candidate geometry, trimming, and optimization workflow input and result rules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from designopt.sso import (
    BoundingBoxRegion,
    Box,
    BoxSsoOptions,
    BoxTrimmingControls,
    ComponentLayout,
    ComponentSsoOptions,
    ComponentTrimmingControls,
    ConvexHullRegion,
    CornerCut,
    CornerRemovalRegion,
    DesignEvaluation,
    LeannessPolicy,
    PlanarCut,
    PlanarRegion,
    PlanarTrimmingOptions,
    RegionDefinition,
    RequirementSpace,
    SamplingControls,
    SamplingResult,
    ShapeSamplingControls,
    ShapeType,
    box_measure_minimum_length,
    box_measure_volume,
    component_trimming_leanness,
    optimize_box,
    optimize_components,
    postprocess_box,
    postprocess_components,
    trim_box,
    trim_components,
    trimming_order,
)
from designopt.sso.component import (
    ComponentTrimResult,
    sample_component_shapes,
)
from designopt.sso.regions.geometry import geometry_change, geometry_is_subset, geometry_key


def _good(points: np.ndarray) -> DesignEvaluation:
    """Return strictly good, physically feasible labels for every controlled row."""
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_sampler(points: object) -> Callable[[Box, int, np.random.Generator], np.ndarray]:
    """Create a box sampler for a controlled example with literal values."""
    values = np.asarray(points, dtype=float)
    return lambda box, count, rng: values.copy()


@pytest.mark.parametrize(
    "constructor", [BoundingBoxRegion, PlanarRegion, CornerRemovalRegion, ConvexHullRegion]
)
def test_undefined_membership_respects_outer_bounds(
    constructor: Callable[..., object] | None,
) -> None:
    """Unavailable geometry still rejects designs outside the declared domain."""
    region = constructor(Box([0, 0], [1, 1]))
    np.testing.assert_array_equal(
        region.classify([[-1, 0], [0.5, 0.5], [1, 2]]).is_inside, [False, True, False]
    )
    assert region.measure is None


@pytest.mark.parametrize(
    "constructor",
    [
        None,
        BoundingBoxRegion,
        ConvexHullRegion,
        CornerRemovalRegion,
    ],
)
@pytest.mark.parametrize("seed", [Box([0.4, 0.4], [0.6, 0.6]), [0.5, 0.5]])
def test_all_good_component_seeds_expand_and_clip(
    constructor: Callable[..., object] | None, seed: object
) -> None:
    """Default and advertised region factories explore outside box/point seeds."""
    result = optimize_components(
        _good,
        seed,
        Box([0, 0], [1, 1]),
        ComponentLayout(([0, 1],), 2),
        options=ComponentSsoOptions(
            candidate_factories=constructor,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            number_samples=8,
            growth_rate=0.2,
            adaptive_growth=False,
            apply_leanness=LeannessPolicy.NEVER,
            use_shape_samples_exploration=False,
            save_samples=True,
            random_state=7,
        ),
    )
    region = result.candidate_regions[0]
    assert np.all(region.sampling_box.lower < 0.4)
    assert np.all(region.sampling_box.upper > 0.6)
    assert np.all(region.sampling_box.lower >= 0)
    assert np.all(region.sampling_box.upper <= 1)
    assert any(
        np.any(item.evaluated_samples < 0.4) or np.any(item.evaluated_samples > 0.6)
        for item in result.iterations
    )
    assert not region.classify([[-0.1, 0.5], [1.1, 0.5]]).is_inside.any()


def test_expanded_fitted_box_samples_new_envelope() -> None:
    """A fitted box's proposal envelope follows its expanded geometry."""
    region = BoundingBoxRegion.fit(Box([0], [1]), [[0.4], [0.6]], [True, True]).expanded(0.2)
    np.testing.assert_allclose(region.sampling_box.as_array(), [[0.2], [0.8]], atol=1e-12)


@pytest.mark.parametrize("constructor", [BoundingBoxRegion, ConvexHullRegion])
def test_generate_replaces_update_accumulates(constructor: Callable[..., object] | None) -> None:
    """Regeneration discards prior evidence while incremental update retains it."""
    first = constructor(Box([0], [1])).generated([[0.1], [0.4]])
    replacement = first.generate_candidate_space([[0.6], [0.9]])
    update = first.update_candidate_space([[0.6], [0.9]])
    assert not replacement.classify([[0.2]]).is_inside[0]
    assert update.classify([[0.2], [0.8]]).is_inside.all()


def test_planar_classification_is_query_batch_invariant() -> None:
    """Appending a distant query cannot change another row's half-space label."""
    region = PlanarRegion(Box([0, 0], [1e16, 1]), cuts=(PlanarCut([0.5, 0], [1, 0], [1, 1]),))
    first = region.classify([[0.49, 0.5]], include_bounding_box=False)
    mixed = region.classify([[0.49, 0.5], [1e16, 0.5]], include_bounding_box=False)
    assert not first.is_inside[0] and not mixed.is_inside[0]
    assert mixed.is_inside[1]


def test_planar_hull_and_fixed_slice_have_literal_measure() -> None:
    """A generated square and one fixed-coordinate slice have exact geometry."""
    region = PlanarRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.2], [0.8, 0.8]])
    vertices, _, area = region.convex_hull()
    assert area == pytest.approx(0.36, abs=1e-12)
    assert np.all(vertices >= 0.2) and np.all(vertices <= 0.8)
    _, _, length = region.convex_hull(fixed_variables=[0.5, np.nan])
    assert length == pytest.approx(0.6, abs=1e-12)


def test_explicit_measure_estimates_preserve_cached_meaning() -> None:
    """Refinement records work, inputs, and source; it preserves stored scalar meaning."""
    region = PlanarRegion(Box([0, 0], [1, 1]), measure_samples=100).generated(
        [[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])]
    )
    scalar = region.measure
    refinement = region.estimate_measure(1000, seed=4, maximum_evaluations=1000)
    repeat = region.estimate_measure(1000, seed=4, maximum_evaluations=0)
    assert refinement.value == pytest.approx(0.5, abs=0.06)
    assert refinement.evaluations == 1000
    assert repeat.cache_hit and repeat.evaluations == 0
    assert repeat.value == pytest.approx(refinement.value, abs=1e-12)
    assert region.measure == pytest.approx(scalar, abs=1e-12)
    with pytest.raises(ValueError, match="maximum_evaluations"):
        region.estimate_measure(1001, maximum_evaluations=1000)


@pytest.mark.parametrize("bad", [[1.9], [-1], [2]])
@pytest.mark.parametrize("operation", [trim_components, component_trimming_leanness])
def test_component_trimming_rejects_invalid_indices(
    operation: Callable[..., object], bad: object
) -> None:
    """Both direct trimming paths reject malformed zero-based removal indices."""
    region = PlanarRegion(Box([0], [1]))
    layout = ComponentLayout(([0],), 1)
    with pytest.raises(ValueError, match="order"):
        if operation is trim_components:
            operation([[0.2], [0.8]], [True, False], bad, (region,), layout)
        else:
            operation([[0.2], [0.8]], [True, False], bad, layout, (region,))


def test_invalid_empty_order_inputs_do_not_bypass_validation() -> None:
    """No-work requests still enforce finite samples and binary masks."""
    layout = ComponentLayout(([0],), 1)
    region = PlanarRegion(Box([0], [1]))
    with pytest.raises(ValueError, match="finite"):
        trim_components([[np.nan]], [True], np.empty((0, 0), int), (region,), layout)
    with pytest.raises(ValueError, match="binary"):
        component_trimming_leanness([[0.2]], [2], [], layout, (region,))


def test_box_omega2_trimming_retains_useful_designs() -> None:
    """Acceptable but physically useless rows cannot displace viable anchors."""
    samples = [[0.5], [0.2], [0.1], [0.9]]

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        return DesignEvaluation(np.where((points > 0.3) & (points < 0.7), 1.0, -1.0), 0.6 - points)

    result = optimize_box(
        evaluator,
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(
            number_samples=4,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            sampler=_fixed_sampler(samples),
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    np.testing.assert_array_equal(
        result.candidate_box.classify([[0.9], [0.2], [0.1]])[0], [True, False, False]
    )


def test_consolidation_accepts_pure_enough_box_before_trim() -> None:
    """Meeting the configured purity preserves the current box before trimming."""
    result = optimize_box(
        lambda points: DesignEvaluation(points - 0.5, -np.ones_like(points)),
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(
            number_samples=3,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=2,
            fixed_consolidation_iterations=False,
            consolidation_purity=0.6,
            sampler=_fixed_sampler([[0.1], [0.2], [0.9]]),
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [1]], atol=1e-12)
    assert result.termination_reason.value == "converged"


def test_failed_exploration_never_claims_convergence() -> None:
    """A rolled-back all-bad sample does not prove successful stabilization."""
    result = optimize_box(
        lambda points: DesignEvaluation(np.ones_like(points), -np.ones_like(points)),
        Box([0.4], [0.6]),
        Box([0], [1]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            number_samples=2,
        ),
    )
    assert result.termination_reason.value == "iteration-limit"
    assert len(result.iterations) == 3


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, [1.0], 1j, None, "invalid"])
def test_initial_measure_rejects_invalid_callback_results(bad: object) -> None:
    """Even a zero-iteration run validates its measure function."""
    with pytest.raises(ValueError, match="measure"):
        optimize_box(
            _good,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(maximum_iterations=0, measure=lambda box, fraction: bad),
        )


def test_geometry_change_detects_equal_volume_movement_and_cut_change() -> None:
    """Set-change checks see translations and moving cuts with unchanged bounds."""
    domain = Box([0, 0], [1, 1])
    first = BoundingBoxRegion(domain, Box([0.1, 0.1], [0.3, 0.3]))
    second = BoundingBoxRegion(domain, Box([0.2, 0.1], [0.4, 0.3]))
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-10)
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -1], [1, 1])])
    second = PlanarRegion(domain).generated([[0, 0], [1, 1]], [PlanarCut([0, 0], [1, -2], [1, 1])])
    assert geometry_change(first, second) > 0.1


def test_geometry_ties_ignore_redundant_descriptions() -> None:
    """Equivalent cut sets have the same canonical key and zero change."""
    domain = Box([0, 0], [1, 1])
    cut = PlanarCut([0.2, 0], [1, 0], [1, 1])
    first = PlanarRegion(domain).generated([[0, 0], [1, 1]], [cut])
    second = first.generated([[0, 0], [1, 1]], [cut, PlanarCut([0.1, 0], [2, 0], [1, 1])])
    assert geometry_key(first) == geometry_key(second)
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-10)


def test_box_exact_measure_tie_uses_canonical_geometry() -> None:
    """A tied objective selects the same geometry under reversed removal orders."""
    samples = [[0.5], [0.2], [0.1], [0.9]]
    result = trim_box(
        samples,
        [False, True, True, True],
        [0],
        Box([0], [1]),
        measure=lambda box, fraction: 1.0,
        passes="single",
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [0.35]], atol=1e-12)

    # Both excluded rows precede the same kept anchors in opposite orders.
    tied = [[0.5], [0.6], [0.2], [0.1], [0.9]]
    for order in ([[0, 1], [1, 0]], [[1, 0], [0, 1]]):
        counterpart = trim_box(
            tied,
            [False, False, True, True, True],
            order,
            Box([0], [1]),
            measure=lambda box, fraction: 1.0,
            passes="single",
        )
        np.testing.assert_allclose(counterpart.candidate_box.as_array(), [[0], [0.35]], atol=1e-12)


def test_bounded_trim_search_reports_incompleteness() -> None:
    """A pass cap is explicit and residual requested exclusions stay visible."""

    class NoProposalRegion(PlanarRegion):
        """Model a region whose excluded point has no admissible geometric update."""

        def propose_trimming(
            self, samples: object, remove_index: int, is_keep: object
        ) -> tuple[np.ndarray, tuple[object, ...]]:
            """Return no proposals while preserving one removal-mask row per sample."""
            del remove_index, is_keep
            return np.empty((len(np.asarray(samples)), 0), dtype=bool), ()

    box = trim_box(
        [[0.2], [0.5], [0.8]],
        [True, False, True],
        [[1, 1]],
        Box([0], [1]),
        controls=BoxTrimmingControls(maximum_passes=1),
    )
    assert box.passes_completed == 1 and not box.search_complete
    component = trim_components(
        [[0.2], [0.8]],
        [True, False],
        [[1, 1]],
        (NoProposalRegion(Box([0], [1])),),
        ComponentLayout(([0],), 1),
        controls=ComponentTrimmingControls(maximum_passes=1),
    )
    assert not component.search_complete and component.residual_exclusions == 1


def test_shape_work_is_preflighted_and_inside_outside_groups_stay_separate() -> None:
    """Simple shapes keep distinct membership groups and honor the row cap."""
    regions = (
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.5], [0.8], [0.9]]),
                np.array([True, True, False, False]),
                np.ones(4, bool),
            ),
        ),
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.3], [0.5], [0.9]]),
                np.array([True, True, False, False]),
                np.ones(4, bool),
            ),
        ),
    )
    layout = ComponentLayout(([0], [1]), 2)
    with pytest.raises(ValueError, match="maximum_shape_samples"):
        sample_component_shapes(
            regions,
            layout,
            Box([0, 0], [1, 1]),
            ShapeType.SIMPLE,
            np.random.default_rng(1),
            controls=ShapeSamplingControls(maximum_shape_samples=3),
        )
    shapes = sample_component_shapes(
        regions,
        layout,
        Box([0, 0], [1, 1]),
        ShapeType.SIMPLE,
        np.random.default_rng(1),
        controls=ShapeSamplingControls(maximum_shape_samples=4),
    ).samples
    assert shapes.shape == (4, 2)
    np.testing.assert_allclose(shapes.min(axis=0), [0.1, 0.1], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.9, 0.9], atol=1e-12)
    # The declared inside group lies below these literal separating thresholds.
    np.testing.assert_array_equal(shapes[:, 0] <= 0.5, shapes[:, 1] <= 0.3)
    assert np.count_nonzero(shapes[:, 0] <= 0.5) == 2


@pytest.mark.parametrize("component", [False, True])
def test_total_and_phase_budgets_count_actual_evaluated_rows(component: bool) -> None:
    """Explicit iteration limits cannot override total or additional phase caps."""
    evaluated_rows = 0

    def counting(points: np.ndarray) -> DesignEvaluation:
        """Count actual model rows independently of optimizer diagnostics."""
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
        random_state=2,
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
        )
    else:
        result = optimize_box(
            counting, Box([0], [1]), Box([0], [1]), options=BoxSsoOptions(**kwargs)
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


def test_zero_domain_normalization_and_consolidation_growth_are_unavailable() -> None:
    """Undefined normalization is NaN and consolidation records no growth rate."""
    result = optimize_box(
        _good,
        [0.5],
        Box([0.5], [0.5]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=0, maximum_consolidation_iterations=1, number_samples=2
        ),
    )
    metrics = postprocess_box(result)
    assert np.isnan(metrics.normalized_measure).all()
    assert np.isnan(metrics.normalized_interval_size_after_trim).all()
    assert result.iterations[0].growth_rate is None


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_no_trim_consolidation_uses_latest_useful_evidence(
    component: bool, policy: LeannessPolicy
) -> None:
    """Latest accepted evidence retains .7/.9 and removes useless .1/.2."""
    points = np.array([[0.1], [0.2], [0.7], [0.9]])

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """Separate acceptability from usefulness on the controlled rows."""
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

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        return box.as_array().copy() if box.lower[0] < 0.25 else np.array([[0.5], [0.5]])

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        """Only the retained midpoint meets the performance requirement."""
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


def test_corner_canonical_faces_ignore_redundant_grid_partition() -> None:
    """Dominated corner cuts do not change the exposed region boundary key."""
    domain = Box([0, 0], [1, 1])
    first = CornerRemovalRegion(domain).generated(
        [[0, 0], [1, 1]], [CornerCut([0.4, 0.4], np.array([True, True]))]
    )
    second = CornerRemovalRegion(domain).generated(
        [[0, 0], [1, 1]],
        [
            CornerCut([0.4, 0.4], np.array([True, True])),
            CornerCut([0.7, 0.7], np.array([True, True])),
        ],
    )
    assert geometry_key(first) == geometry_key(second)
    assert geometry_change(first, second) == pytest.approx(0.0, abs=1e-12)


def test_corner_key_merges_l_shaped_faces_in_coordinate_order() -> None:
    """A cube without one octant has twelve merged faces, three of them L-shaped pairs."""
    region = CornerRemovalRegion(
        Box(np.zeros(3), np.full(3, 2.0)),
        cuts=(CornerCut([1.0, 1.0, 1.0], np.array([True, True, True])),),
    )
    # Face rows: axis, plane, lower and upper limits of the other two axes (unit coordinates).
    # Each L-shaped outer face first merges along its first in-plane coordinate.
    faces = [
        [axis, plane, *limits]
        for axis in (0.0, 1.0, 2.0)
        for plane, limits in (
            (0.0, [0.0, 0.0, 1.0, 1.0]),
            (0.5, [0.5, 0.5, 1.0, 1.0]),
            (1.0, [0.0, 0.0, 1.0, 0.5]),
            (1.0, [0.0, 0.5, 0.5, 1.0]),
        )
    ]
    expected = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, *np.ravel(faces))
    assert geometry_key(region) == pytest.approx(expected, abs=1e-12)


def test_corner_key_ignores_redundant_partition_in_three_dimensions() -> None:
    """A dominated cut refines the face partition, but the merged key is unchanged."""
    domain = Box(np.zeros(3), np.full(3, 2.0))
    corner = CornerCut([1.0, 1.0, 1.0], np.array([True, True, True]))
    dominated = CornerCut([1.5, 1.5, 1.5], np.array([True, True, True]))
    coarse = CornerRemovalRegion(domain, cuts=(corner,))
    refined = CornerRemovalRegion(domain, cuts=(dominated, corner))
    assert geometry_key(refined) == geometry_key(coarse)


@pytest.mark.parametrize("custom_cost", [False, True])
def test_unavailable_component_preserves_complete_product_viability(custom_cost: bool) -> None:
    """The literal three-component case keeps three viable product designs."""
    domain = Box([-3], [4])
    trimming_options = PlanarTrimmingOptions(reference_designs="center", normalize_variables=False)
    regions = (
        PlanarRegion(domain, sampling_bounds=Box([-1], [1]), trimming_options=trimming_options),
        PlanarRegion(domain, sampling_bounds=domain, trimming_options=trimming_options),
        PlanarRegion(domain, sampling_bounds=domain, trimming_options=trimming_options),
    )
    points = np.array(
        [[0, 0, 0], [0, -1, -1], [0, 3, -1], [0, 3, 3], [0, 3, 3], [2, -2, 3], [2, -2, 3]],
        dtype=float,
    )

    criteria = {}
    if custom_cost:
        criteria["component_choice"] = lambda diagnostic: (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
        )
    result = trim_components(
        points,
        [False, True, True, True, True, True, True],
        [0],
        regions,
        ComponentLayout(([0], [1], [2]), 3),
        passes="single",
        **criteria,
    )
    inside = np.logical_and.reduce(
        [
            region.classify(points[:, indices]).is_inside
            for region, indices in zip(result.regions, ([0], [1], [2]), strict=True)
        ]
    )
    np.testing.assert_array_equal(inside, [False, False, True, True, True, False, False])


@pytest.mark.parametrize("policy", [LeannessPolicy.ALWAYS, LeannessPolicy.END_ONLY])
def test_useful_shape_rows_are_intermediate_anchors_only(policy: LeannessPolicy) -> None:
    """A useful artificial .7 shape row cannot protect final leanness geometry."""
    points = np.array([[0.2], [0.8]])
    observed_anchors: list[np.ndarray] = []

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """Only .2 is useful among the actual evaluated rows."""
        return DesignEvaluation(-np.ones_like(values), values - 0.5)

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        regions: tuple[object, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Observe the artificial row as a viable construction anchor."""
        assert viable[np.isclose(samples[:, 0], 0.7)].all()
        assert np.any(np.isclose(samples[:, 0], 0.7))
        observed_anchors.append(samples[viable].copy())
        return ComponentTrimResult(regions, np.array([1.0]), (None,))

    result = optimize_components(
        evaluator,
        Box([0], [1]),
        Box([0], [1]),
        ComponentLayout(([0],), 1),
        options=ComponentSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            adaptive_growth=False,
            apply_leanness=policy,
            trimmer=trimmer,
            candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                points, np.empty((0, 1)), count, 1
            ),
            shape_sampler=lambda *args, controls: SamplingResult(
                np.array([[0.7]]), np.empty((0, 1)), 0, 0
            ),
            shape_samples_useful_exploration=True,
        ),
    )
    np.testing.assert_array_equal(
        result.candidate_regions[0].classify([[0.2], [0.7]]).is_inside, [True, False]
    )
    assert observed_anchors
    assert any(np.any(np.isclose(anchors[:, 0], 0.7)) for anchors in observed_anchors)
    assert result.final_measure == pytest.approx(0.5, abs=1e-10)
    assert postprocess_components(result).final_measure == pytest.approx(0.5, abs=1e-10)
    if policy is LeannessPolicy.END_ONLY:
        assert result.iterations[-1].measure_after_trim == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("component", [False, True])
def test_partial_trim_search_records_honest_iteration_evidence(component: bool) -> None:
    """A one-pass full-search cap does not claim exhaustive convergence."""
    points = np.array([[0.2], [0.8]])

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """The upper row is excluded, while the lower row is jointly viable."""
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


def test_undefined_hull_geometry_uses_its_explicit_seed_envelope() -> None:
    """Uninitialized hull and bounded-box seeds represent the same set."""
    domain, seed = Box([0, 0], [1, 1]), Box([0.2, 0.3], [0.4, 0.6])
    hull, bounded = ConvexHullRegion(domain, sampling_bounds=seed), BoundingBoxRegion(domain, seed)
    assert geometry_key(hull) == geometry_key(bounded)
    assert geometry_change(hull, bounded) == pytest.approx(0.0, abs=1e-12)


def test_empty_corner_geometry_has_a_deterministic_key() -> None:
    """An empty region can participate in a geometry comparison."""
    empty = CornerRemovalRegion(
        Box([0, 0], [1, 1]), cuts=(CornerCut([-1, -1], np.array([True, True])),)
    )
    assert geometry_key(empty) == geometry_key(empty.generated([[0, 0], [1, 1]], empty.cuts))
    assert geometry_change(empty, empty) == pytest.approx(0.0, abs=1e-12)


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
    """All requirement spaces preserve the distinct joint and acceptance roles."""
    points = np.array([[0.1], [0.3], [0.6], [0.9]])
    observed: list[tuple[np.ndarray, set[int]]] = []

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """Produce the four literal performance/physical combinations."""
        return DesignEvaluation(np.array([[-1], [-1], [1], [1]]), np.array([[-1], [1], [-1], [1]]))

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        candidate: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Observe joint anchors and rejected indices at the extension boundary."""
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


def test_score_ties_are_stable_in_both_explicit_orders() -> None:
    """Equal scores retain declared row order in ascending and descending columns."""
    np.testing.assert_array_equal(trimming_order([True] * 3, [1, 1, 2]), [[0, 2], [1, 0], [2, 1]])
    with pytest.raises(ValueError, match="score"):
        trimming_order([True], [-np.inf])


@pytest.mark.parametrize("component", [False, True])
@pytest.mark.parametrize("values", [np.array([[0.9]]), np.array([[0.5 + 1j]])])
def test_sampler_rejects_outside_and_nonreal_rows_before_evaluation(
    component: bool,
    values: np.ndarray,
) -> None:
    """Extension samples must be real and contained in the active candidate."""

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        """Make premature evaluator work fail loudly for this boundary controlled test example."""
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


def test_geometry_work_cap_preflights_boundary_construction() -> None:
    """Small explicit limits reject corner grids and box vertices before construction."""
    domain = Box([0, 0], [1, 1])
    region = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_key(region, maximum_cells=3)
    with pytest.raises(ValueError, match="maximum_cells"):
        geometry_key(BoundingBoxRegion(domain), maximum_cells=3)


def test_disabled_adaptation_supports_purity_endpoint_and_zero_geometry_tolerance() -> None:
    """Disabled adaptation permits useful zero-growth and purity endpoint controls."""
    result = optimize_box(
        _good,
        Box([0.4], [0.6]),
        Box([0], [1]),
        options=BoxSsoOptions(
            adaptive_growth=False,
            growth_rate=0,
            maximum_growth_rate=0,
            maximum_growth_factor=0,
            minimum_growth_factor=0,
            maximum_purity_for_adaptation=1,
            target_accepted_fraction=0,
            exploration_geometry_tolerance=0,
            fixed_exploration_iterations=False,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            apply_leanness=LeannessPolicy.NEVER,
            number_samples=2,
        ),
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.4], [0.6]], atol=1e-12)
    assert result.termination_reason.value == "converged"
    with pytest.raises(ValueError, match="maximum_purity_for_adaptation"):
        BoxSsoOptions(maximum_purity_for_adaptation=1)


@pytest.mark.parametrize("measure", [box_measure_volume, box_measure_minimum_length])
@pytest.mark.parametrize("weight", [0, -1, np.nan, np.inf])
def test_box_measures_reject_invalid_exponents_and_divisors(
    measure: Callable[..., float],
    weight: float,
) -> None:
    """Both public weight input and result rules reject nonpositive or NaN or infinite values."""
    with pytest.raises(ValueError, match="weight"):
        measure(Box([0, 0], [2, 3]), weight=weight)


def test_box_geometry_change_uses_region_bounds_instead_of_relaxed_proposals() -> None:
    """A slack proposal envelope cannot conceal changed accepted box geometry."""
    first = BoundingBoxRegion.fit(
        Box([0], [1]),
        [[0.2], [0.4], [0.6], [0.8]],
        [False, True, True, False],
        sampling_box_slack=1,
    )
    second = first.expanded(0.1)
    assert geometry_change(first, second) == pytest.approx(0.1, abs=1e-12)


def test_custom_component_trim_cannot_expand_the_active_candidate() -> None:
    """Preserving the outer domain does not authorize expanded trim geometry."""

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        """Make the upper row unacceptable so consolidation invokes trimming."""
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        regions: tuple[object, ...],
        layout: ComponentLayout,
        **options: object,
    ) -> ComponentTrimResult:
        """Return an invalid expansion with the original declared outer domain."""
        return ComponentTrimResult((PlanarRegion(Box([0], [1])),), np.array([1.0]), (None,))

    with pytest.raises(ValueError, match=r"trimmer.*contained"):
        optimize_components(
            evaluator,
            Box([0.4], [0.6]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                number_samples=2,
                maximum_exploration_iterations=0,
                maximum_consolidation_iterations=1,
                use_shape_samples_consolidation=False,
                trimmer=trimmer,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    np.array([[0.4], [0.6]]), np.empty((0, 1)), count, 1
                ),
            ),
        )


def test_geometry_subset_guard_checks_convex_and_corner_sets() -> None:
    """The containment helper distinguishes literal inner/outer sets and corner cuts."""
    domain = Box([0, 0], [1, 1])
    whole = BoundingBoxRegion(domain)
    inner = BoundingBoxRegion(domain, Box([0.2, 0.2], [0.8, 0.8]))
    assert geometry_is_subset(inner, whole)
    assert not geometry_is_subset(whole, inner)
    corner = CornerRemovalRegion(domain, cuts=(CornerCut([0.5, 0.5], [True, True]),))
    smaller = CornerRemovalRegion(domain, cuts=(CornerCut([0.3, 0.3], [True, True]),))
    assert geometry_is_subset(smaller, corner)
    assert not geometry_is_subset(corner, smaller)


@pytest.mark.parametrize("component", [False, True])
def test_custom_trim_unknown_work_facts_remain_unavailable(component: bool) -> None:
    """A configured function can return geometry without falsely reporting a completed search."""

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        """The upper evaluated row is a requested exclusion."""
        return DesignEvaluation(points - 0.5, -np.ones_like(points))

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        candidate: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Return the candidate unchanged, with search work facts omitted."""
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
    assert result.termination_reason.value == "iteration-limit"


@pytest.mark.parametrize("component", [False, True])
def test_adaptation_uses_the_actual_pre_growth_measure(component: bool) -> None:
    """The .04 to .16 growth and .09 trim controlled test example yields rate .120742."""
    points = np.array([[0.4, 0.4], [0.6, 0.4], [0.4, 0.6], [0.6, 0.6]])
    domain, initial, trimmed = (
        Box([0, 0], [1, 1]),
        Box([0.4, 0.4], [0.6, 0.6]),
        Box([0.35, 0.35], [0.65, 0.65]),
    )

    def evaluator(values: np.ndarray) -> DesignEvaluation:
        """Return the controlled purity .75 and usefulness one."""
        return DesignEvaluation(np.array([[-1], [-1], [-1], [1]]), -np.ones((4, 1)))

    def trimmer(
        samples: np.ndarray,
        viable: np.ndarray,
        order: np.ndarray,
        candidate: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Keep the controlled .09 geometric measure after each trim."""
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


def test_advanced_shape_complements_use_the_configured_candidate_sampler() -> None:
    """Each component's boundary is combined with the configured feasible complement."""
    domain = Box([0], [1])
    regions = (
        PlanarRegion(domain).generated([[0.2], [0.8]]),
        PlanarRegion(domain).generated([[0.3], [0.7]]),
    )

    def sampler(
        regions: tuple[object, ...],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Provide literal feasible complements independent of implementation scheduling."""
        return SamplingResult(np.tile([0.5, 0.6], (count, 1)), np.empty((0, 2)), count, 1)

    shapes = sample_component_shapes(
        regions,
        ComponentLayout(([0], [1]), 2),
        Box([0.2, 0.3], [0.8, 0.7]),
        ShapeType.ADVANCED,
        np.random.default_rng(0),
        controls=ShapeSamplingControls(maximum_shape_samples=4, candidate_sampler=sampler),
    ).samples
    assert Box([0.2, 0.3], [0.8, 0.7]).classify(shapes)[0].all()
    np.testing.assert_allclose(shapes.min(axis=0), [0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.8, 0.7], atol=1e-12)
    # One coordinate defines a boundary; the other uses its configured complement.
    assert np.all(np.isclose(shapes[:, 0], 0.5) ^ np.isclose(shapes[:, 1], 0.6))


@pytest.mark.parametrize("cap, completes", [(3, False), (4, True)])
def test_advanced_complement_cap_applies_to_a_custom_candidate_sampler(
    cap: int, completes: bool
) -> None:
    """Each complement call needs rows * components proposals, whatever sampler is configured."""
    domain = Box([0], [1])
    regions = (
        PlanarRegion(domain).generated([[0.2], [0.8]]),
        PlanarRegion(domain).generated([[0.3], [0.7]]),
    )
    received: list[SamplingControls] = []

    def sampler(
        regions: tuple[object, ...],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return literal feasible complements and keep the received controls."""
        received.append(controls)
        return SamplingResult(np.tile([0.5, 0.6], (count, 1)), np.empty((0, 2)), count, 1)

    candidate_controls = SamplingControls(maximum_evaluations=cap, maximum_padding=0)
    controls = ShapeSamplingControls(
        candidate_sampler=sampler, candidate_controls=candidate_controls
    )
    arguments = (
        regions,
        ComponentLayout(([0], [1]), 2),
        Box([0.2, 0.3], [0.8, 0.7]),
        ShapeType.ADVANCED,
        np.random.default_rng(0),
    )
    if not completes:
        # Two boundary rows in each of two components need at least four proposals.
        with pytest.raises(RuntimeError, match="maximum_evaluations"):
            sample_component_shapes(*arguments, controls=controls)
        return
    shapes = sample_component_shapes(*arguments, controls=controls)
    assert shapes.samples.shape == (4, 2)
    assert received and all(item == candidate_controls for item in received)
    # The custom sampler reports two proposals and one batch for each component call.
    assert (shapes.attempted_count, shapes.batches) == (4, 2)
