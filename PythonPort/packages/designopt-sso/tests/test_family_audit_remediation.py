"""Test independent family feasibility, explicit search limits, and reusable owned results.

Small analytic regions and literal partitions provide independent expected results.
Injected proposals isolate final acceptance from numerical solver convergence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from designopt.core.geometry import Box
from designopt.sso.family import (
    AssignmentMetaheuristicResult,
    AssignmentScheme,
    CommonDesignResult,
    ComponentAssignmentSchemes,
    OptimizationResult,
    RandomGroupingOptions,
    SearchCache,
    component_cumulative_score,
    component_product_family_constraints,
    find_common_design,
    optimize_box_product_family_exhaustive,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    random_compatible_groups,
    restricted_assignment_schemes,
    scipy_bounded_optimizer,
)
from designopt.sso.regions import AnalyticalRegion


class ThresholdRegion:
    """Accept x through .5 within unit bounds and retain a small engineering score."""

    def __init__(self, scale: float) -> None:
        """Set the score scale independently of the physical membership boundary."""
        self.lower_bounds = np.array([0.0])
        self.upper_bounds = np.array([1.0])
        self.scale = scale

    def contains(self, samples: np.ndarray) -> np.ndarray:
        """Return membership from the physical threshold, independently of score scale."""
        return (samples[:, 0] >= 0.0) & (samples[:, 0] <= 0.5)

    def classify(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return physical membership and the signed distance times its scale."""
        return self.contains(samples), (samples[:, 0] - 0.5) * self.scale


def propose_point(
    objective: Callable[[np.ndarray], float],
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    constraint: object,
) -> OptimizationResult:
    """Propose .9 in every coordinate without claiming constraint feasibility."""
    point = np.full(initial.shape, 0.9)
    return OptimizationResult(point, objective(point))


@pytest.mark.parametrize("scale", [1e-9, 1e-12])
@pytest.mark.parametrize("use_variant_score", [False, True])
def test_component_proposal_requires_membership_at_small_score_scales(
    scale: float, use_variant_score: bool
) -> None:
    """Reject .9 and retain .5 although the outside positive score is below solver tolerance."""
    region = ThresholdRegion(scale)
    result = optimize_component_product_family_exhaustive(
        lambda point, assignment: -float(point[0]),
        [region],
        assignment_schemes=[AssignmentScheme((0,))],
        assignment_bounds=[([0.0], [1.0])],
        optimizer=propose_point,
        use_variant_score=use_variant_score,
    )
    np.testing.assert_allclose(result.best.optimization.design, [0.5], atol=1e-12)
    assert result.best.optimization.cost == pytest.approx(-0.5)
    np.testing.assert_allclose(
        component_cumulative_score([[0.9]], [region], use_variant_score=False),
        [0.4 * scale],
        rtol=1e-12,
        atol=1e-25,
    )
    residuals = component_product_family_constraints(
        [[0.5], [0.9]], [region], AssignmentScheme((0,))
    )
    assert np.all(residuals[0] <= 0.0)
    assert np.any(residuals[1] > 0.0)


def test_metaheuristic_component_proposal_preserves_verified_initial_witness() -> None:
    """The nested family solver rejects .9 and retains the feasible .25 common-design witness."""
    region = ThresholdRegion(1e-12)

    def finder(regions: object) -> CommonDesignResult:
        """Supply the manually feasible quarter-interval witness."""
        return CommonDesignResult(True, np.array([0.25]), -0.25e-12, 0)

    def outer(
        objective: Callable, lower: np.ndarray, upper: np.ndarray
    ) -> AssignmentMetaheuristicResult:
        """Select the sole single-variant assignment and evaluate its cost."""
        labels = np.array([], dtype=np.int64)
        objective(labels)
        return AssignmentMetaheuristicResult(labels)

    result = optimize_component_product_family_metaheuristic(
        lambda point, assignment: -float(point[0]),
        [region],
        optimizer=propose_point,
        metaheuristic=outer,
        common_design_finder=finder,
    )
    np.testing.assert_allclose(result.candidate.optimization.design, [0.25], atol=1e-12)


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("residual", [-1.5e-8, -0.5e-8, 0.5e-8, 1e-8, 1.5e-8])
def test_final_family_equality_applies_absolute_tolerance_once(kind: str, residual: float) -> None:
    """Final family acceptance uses absolute equality residual at most 1e-8 in both routes."""

    def constraint(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return one satisfied inequality and the controlled signed equality."""
        return np.array([-1.0]), np.array([residual])

    settings = {"optimizer": propose_point, "constraint_function": constraint}
    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            lambda point, assignment: -float(point[0]), np.array([[[0.0]], [[1.0]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            lambda point, assignment: -float(point[0]),
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            **settings,
        )
    if abs(residual) <= 1e-8:
        np.testing.assert_allclose(result.best.optimization.design, [0.9], atol=1e-12)
    else:
        assert result.candidates[0].optimization.design is None
        assert np.isposinf(result.candidates[0].optimization.cost)
    common = find_common_design(
        [AnalyticalRegion(Box([0.0], [1.0]))],
        known_designs=[[0.9]],
        check_score_optimization=False,
        constraint_function=constraint,
    )
    assert common.feasible == (abs(residual) <= 1e-8)


@pytest.mark.parametrize("kind", ["box", "component"])
@pytest.mark.parametrize("residual", [1e-8, 1.01e-8])
def test_final_family_retains_existing_inequality_tolerance(kind: str, residual: float) -> None:
    """A plain inequality keeps its existing 1e-8 final acceptance allowance."""
    settings = {
        "optimizer": propose_point,
        "constraint_function": lambda point: np.array([residual]),
    }

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Favor the proposed larger coordinate when its inequality is accepted."""
        return -float(point[0])

    if kind == "box":
        result = optimize_box_product_family_exhaustive(
            cost, np.array([[[0.0]], [[1.0]]]), **settings
        ).components[0]
    else:
        result = optimize_component_product_family_exhaustive(
            cost,
            [AnalyticalRegion(Box([0.0], [1.0]))],
            assignment_schemes=[AssignmentScheme((0,))],
            assignment_bounds=[([0.0], [1.0])],
            **settings,
        )
    assert (result.candidates[0].optimization.design is not None) == (residual <= 1e-8)


def test_restricted_result_limit_is_independent_of_partial_search_work() -> None:
    """One allowed whole-family group fits a one-result limit despite eight variants."""
    patterns = np.ones((1, 8), dtype=bool)
    assert restricted_assignment_schemes(patterns, maximum_schemes=1) == (
        AssignmentScheme((0,) * 8),
    )
    with pytest.raises(OverflowError, match="maximum_states"):
        restricted_assignment_schemes(patterns, maximum_schemes=1, maximum_states=1)
    with pytest.raises(ValueError, match="maximum_states"):
        restricted_assignment_schemes(patterns, maximum_states=-1)


def test_restricted_component_result_limit_counts_retained_schemes() -> None:
    """Independent component matrices each contribute their sole whole-family assignment."""
    patterns = [np.ones((1, 8), dtype=bool), np.eye(3, dtype=bool)]
    result = restricted_assignment_schemes(patterns, maximum_schemes=2)
    assert result.schemes_by_component == (
        (AssignmentScheme((0,) * 8),),
        (AssignmentScheme((0, 1, 2)),),
    )
    with pytest.raises(OverflowError, match="scheme"):
        restricted_assignment_schemes(patterns, maximum_schemes=1)


@pytest.mark.parametrize("batch_kind", ["numeric", "object", "list"])
def test_oversized_sampler_is_rejected_before_region_classification(batch_kind: str) -> None:
    """Reject oversized batches before library conversion or region classification."""

    class UnconvertedValue:
        """Fail if invalid batch objects reach library-owned numeric conversion."""

        def __float__(self) -> float:
            """An oversized batch must be rejected before numeric conversion."""
            pytest.fail("oversized sampler reached numeric conversion")

    batch = (
        np.full((10, 1), UnconvertedValue(), dtype=object)
        if batch_kind == "object"
        else [[0.25]] * 10
        if batch_kind == "list"
        else np.full((10, 1), 0.25)
    )

    class UnqueriedRegion(ThresholdRegion):
        """Fail if oversized rows cross the sampler validation boundary."""

        def classify(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """An invalid sampler batch must not reach native region classification."""
            pytest.fail("oversized sampler reached region classification")

    with pytest.raises(ValueError, match="number_samples"):
        random_compatible_groups(
            [UnqueriedRegion(1.0)],
            options=RandomGroupingOptions(
                number_samples=1, maximum_classification_cells=1, maximum_work_bytes=72
            ),
            sampler=lambda lower, upper, count, rng: batch,
        )


@pytest.mark.parametrize("frequent_first", [False, True])
def test_random_pattern_ties_use_frequency_before_best_worst_score(frequent_first: bool) -> None:
    """Equal pattern frequency selects the better -0.5 score; larger frequency keeps priority."""
    regions = [
        AnalyticalRegion(
            Box([0.0], [1.0]), lambda samples: np.maximum(-samples[:, 0], samples[:, 0] - 1)
        ),
        AnalyticalRegion(
            Box([2.0], [3.0]), lambda samples: np.maximum(2 - samples[:, 0], samples[:, 0] - 3)
        ),
    ]
    count = 3 if frequent_first else 2

    def sampler(
        lower: np.ndarray, upper: np.ndarray, count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Provide asymmetric observed scores, then the remaining interval's midpoint."""
        if np.allclose(lower, [0.0], atol=1e-12) and np.allclose(upper, [3.0], atol=1e-12):
            return np.array([[0.9], [0.8], [2.5]]) if frequent_first else np.array([[0.9], [2.5]])
        return np.tile((lower + upper) / 2, (count, 1))

    result = random_compatible_groups(
        regions,
        options=RandomGroupingOptions(number_samples=count, maximum_sampling_attempts=1),
        sampler=sampler,
    )
    np.testing.assert_allclose(
        result.designs, [[0.8 if frequent_first else 0.5], [2.5]], atol=1e-12
    )
    assert result.assignment == AssignmentScheme((0, 1))


@pytest.mark.parametrize("prepared_change", ["bounds", "initial"])
def test_prepared_collection_reuses_answers_and_invalidates_only_changed_assignment(
    prepared_change: str,
) -> None:
    """Reuse both prepared answers. Changed bounds or starts recompute only their assignment."""
    regions = [AnalyticalRegion(Box([0.0], [1.0])) for _ in range(2)]
    cache = SearchCache()
    bounds = [(np.array([0.0]), np.array([1.0])), (np.array([0.0, 0.0]), np.array([1.0, 1.0]))]

    def optimizer(
        objective: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> OptimizationResult:
        """Return the feasible prepared initial design with its analytic squared cost."""
        return OptimizationResult(initial, objective(initial))

    settings = {
        "assignment_schemes": [AssignmentScheme((0, 0)), AssignmentScheme((0, 1))],
        "assignment_bounds": bounds,
        "optimizer": optimizer,
        "cache": cache,
        "rng": np.random.default_rng(14),
    }
    initial = [np.array([0.5]), np.array([0.5, 0.5])]
    if prepared_change == "initial":
        settings["initial_designs"] = initial

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Return the analytic squared coordinate norm for cache invalidation checks."""
        return float(point @ point)

    first = optimize_component_product_family_exhaustive(cost, regions, **settings)
    second = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert (
        first.diagnostics.assignment_evaluations == second.diagnostics.assignment_evaluations == 2
    )
    assert second.diagnostics.cache_hits == 2
    np.testing.assert_allclose(second.candidates[1].optimization.design, [0.5, 0.5], atol=1e-12)
    stored = cache.get_subproblem(AssignmentScheme((0, 1)))
    assert stored is not None
    np.testing.assert_allclose(stored.design, [0.5, 0.5], atol=1e-12)
    if prepared_change == "bounds":
        bounds[1][0][0] = 0.2
    else:
        initial[1][0] = 0.6
    changed = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert changed.diagnostics.assignment_evaluations == 3
    np.testing.assert_allclose(changed.candidates[1].optimization.design, [0.6, 0.5], atol=1e-12)
    assert changed.candidates[1].optimization.cost == pytest.approx(0.61)
    regions[0] = AnalyticalRegion(Box([0.0], [0.4]))
    invalidated = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert invalidated.diagnostics.assignment_evaluations == 5
    assert all(candidate.optimization.design is None for candidate in invalidated.candidates)


@pytest.mark.parametrize(
    "mode_kind",
    [
        "scalar",
        "nested_value",
        "nested_key",
        "sequence",
        "record",
        "object_array",
        "set",
        "float_integer",
        "signed_zero",
    ],
)
def test_family_cache_invalidates_type_sensitive_constraint_policy(mode_kind: str) -> None:
    """Invalidate equal-valued options when their types change current constraint feasibility."""

    @dataclass(frozen=True)
    class EnabledPolicy:
        """One supported policy type with a Boolean field."""

        enabled: bool = True

    @dataclass(frozen=True)
    class UnsupportedPolicy:
        """A distinct policy type with the same field value."""

        enabled: bool = True

    allowed_modes: dict[str, object] = {
        "scalar": True,
        "nested_value": {"enabled": True},
        "nested_key": {True: "enabled"},
        "sequence": [True],
        "record": EnabledPolicy(),
        "object_array": np.array([{"enabled": True}], dtype=object),
        "set": {True},
        "float_integer": 1.0,
        "signed_zero": -0.0,
    }
    changed_modes: dict[str, object] = {
        "scalar": 1,
        "nested_value": {"enabled": 1},
        "nested_key": {1: "enabled"},
        "sequence": (True,),
        "record": UnsupportedPolicy(),
        "object_array": allowed_modes["object_array"],
        "set": allowed_modes["set"],
        "float_integer": 1,
        "signed_zero": 0.0,
    }

    def constraint(point: np.ndarray, mode: object) -> np.ndarray:
        """Accept the first policy representation and reject its later equal-valued alternative."""
        if mode_kind == "scalar":
            accepted = type(mode) is bool
        elif mode_kind == "nested_value":
            accepted = type(mode["enabled"]) is bool
        elif mode_kind == "nested_key":
            accepted = type(next(iter(mode))) is bool
        elif mode_kind == "sequence":
            accepted = isinstance(mode, list)
        elif mode_kind == "record":
            accepted = isinstance(mode, EnabledPolicy)
        elif mode_kind == "object_array":
            accepted = type(mode[0]["enabled"]) is bool
        elif mode_kind == "set":
            accepted = type(next(iter(mode))) is bool
        elif mode_kind == "float_integer":
            accepted = type(mode) is float
        else:
            accepted = bool(np.signbit(mode))
        return np.array([-1.0 if accepted else 1.0])

    def optimizer(
        objective: Callable,
        initial: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        constraint: object,
    ) -> OptimizationResult:
        """Return the midpoint proposal for independent coordinator qualification."""
        return OptimizationResult(initial, objective(initial))

    def cost(point: np.ndarray, assignment: AssignmentScheme) -> float:
        """Return a finite analytic squared coordinate cost."""
        return float(point @ point)

    regions = [AnalyticalRegion(Box([0.0], [1.0]))]
    constraint_options = {"mode": allowed_modes[mode_kind]}
    settings = {
        "assignment_schemes": [AssignmentScheme((0,))],
        "assignment_bounds": [([0.0], [1.0])],
        "optimizer": optimizer,
        "constraint_function": constraint,
        "constraint_options": constraint_options,
        "cache": SearchCache(),
        "rng": np.random.default_rng(31),
    }
    first = optimize_component_product_family_exhaustive(cost, regions, **settings)
    repeated = optimize_component_product_family_exhaustive(cost, regions, **settings)
    np.testing.assert_allclose(first.candidates[0].optimization.design, [0.5], atol=1e-12)
    assert repeated.diagnostics.assignment_evaluations == 1
    assert repeated.diagnostics.cache_hits == 1
    if mode_kind == "object_array":
        allowed_modes["object_array"][0]["enabled"] = 1
    elif mode_kind == "set":
        allowed_modes["set"].clear()
        allowed_modes["set"].add(1)
    constraint_options["mode"] = changed_modes[mode_kind]
    changed = optimize_component_product_family_exhaustive(cost, regions, **settings)
    assert changed.diagnostics.assignment_evaluations == 2
    assert changed.candidates[0].optimization.design is None
    assert np.isposinf(changed.candidates[0].optimization.cost)


def test_component_scheme_record_owns_nested_sequences_after_pickle() -> None:
    """Caller edits cannot change immutable stored schemes before or after serialization."""
    shared = AssignmentScheme((0, 0))
    inputs = [[shared]]
    record = ComponentAssignmentSchemes(inputs)  # type: ignore[arg-type]
    inputs[0].append(AssignmentScheme((0, 1)))
    inputs.append([])
    assert record.schemes_by_component == ((shared,),)
    assert pickle.loads(pickle.dumps(record)).schemes_by_component == ((shared,),)
    with pytest.raises(TypeError, match="AssignmentScheme"):
        ComponentAssignmentSchemes([[(0, 0)]])  # type: ignore[arg-type]


def test_direct_scipy_adapter_retains_failed_proposal_for_caller_qualification() -> None:
    """An impossible constraint retains a failed proposal and its solver diagnostics."""
    result = scipy_bounded_optimizer(
        lambda point: float(point @ point),
        np.array([0.5]),
        np.array([0.0]),
        np.array([1.0]),
        lambda point: np.array([1.0]),
        options={"maxiter": 2},
    )
    assert result.design is not None
    assert np.isfinite(result.cost)
    assert not result.output.success
