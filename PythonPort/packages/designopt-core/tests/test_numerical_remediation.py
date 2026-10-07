"""Check differentiation, distance, and sampling with controlled numeric fixtures.

Fixtures are the supplied inputs and collaborators used to set up each test.

Analytic derivatives and explicit resource limits distinguish valid computations from
unrepresentable steps or excessive known work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.geometry import Box, Ellipsoid, convex_hull
from designopt.core.geometry.convex_hull import find_triangulation_facets
from designopt.core.grid import compute_design_space_grid_value
from designopt.core.numdiff import (
    DerivativePolicy,
    gradient,
    gradient_from_function_values,
    hessian,
)
from designopt.core.regions import (
    DistanceMetricError,
    closest_points_with_different_labels,
    select_max_distance,
    sort_min_distance,
)
from designopt.core.resources import ResourceBudgetPolicy
from designopt.core.sampling import HitAndRunOptions, point_hit_and_run_sample


@pytest.mark.parametrize("retain_trace", [True, False])
@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_derivative_memory_budget_includes_response_width(
    differentiate: object, retain_trace: bool
) -> None:
    """Reject derivative arrays wider than the supplied memory estimate allows."""

    def quadratic(points: np.ndarray) -> np.ndarray:
        """Return one hundred output groups with the same analytic quadratic value."""
        return np.repeat(np.sum(points**2, axis=1)[:, None], 100, axis=1)

    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        differentiate(
            quadratic,
            [[0.0, 0.0]],
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=2_000),
            retain_evaluation_trace=retain_trace,
        )


def test_hessian_sufficient_budget_preserves_analytic_result_and_tuple_channels() -> None:
    """A shared planner admits two channels together when their arrays fit."""

    result = hessian(
        lambda rows: (np.sum(rows**2, axis=1), 3.0 * np.sum(rows**2, axis=1)),
        [[0.0, 0.0]],
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=10_000),
    )
    assert isinstance(result, tuple)
    assert_allclose(result[0].values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-10)
    assert_allclose(result[1].values[0, 0], [[6.0, 0.0], [0.0, 6.0]], atol=1e-10)


def test_hessian_trace_can_be_omitted_to_fit_owned_memory_budget() -> None:
    """Dropping stored evaluation points and values admits the same derivatives under a tighter
    cap. Both paths include scratch arrays for stable derivative accumulation.
    """

    policy = ResourceBudgetPolicy(maximum_memory_estimate_bytes=1_000)

    def function(rows: np.ndarray) -> np.ndarray:
        """Return the scalar value of the controlled quadratic function."""
        return np.sum(rows**2, axis=1)

    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        hessian(function, [[0.0, 0.0]], resource_policy=policy)
    result = hessian(function, [[0.0, 0.0]], resource_policy=policy, retain_evaluation_trace=False)
    assert_allclose(result.values[0, 0], [[2.0, 0.0], [0.0, 2.0]], atol=1e-10)
    assert result.evaluation_points.shape == (0, 2)
    assert result.function_values.shape == (0, 1)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_unrepresentable_derivative_steps_fail_before_callback(differentiate: object) -> None:
    """A collapsed requested offset cannot silently yield a zero derivative."""

    def unavailable(_: np.ndarray) -> object:
        """Raise if rejected derivative planning still calls the supplied function."""
        pytest.fail("callback called with an unrepresentable stencil")

    with pytest.raises(ValueError, match="step_size"):
        differentiate(unavailable, [[1e20]], step_size=1e-6)


def test_large_origin_default_gradient_reports_material_step_rounding() -> None:
    """The absolute default diagnoses significant offset rounding at a large origin."""

    with pytest.raises(ValueError, match="step_size"):
        gradient(lambda rows: rows[:, 0] - 1e10, [[1e10]])


def test_representable_scaled_stencils_differentiate_translated_functions() -> None:
    """Relative or representable absolute steps recover literal derivatives."""

    first = gradient(lambda rows: rows[:, 0] - 1e20, [[1e20]], use_relative_step_size=True)
    second = hessian(lambda rows: (rows[:, 0] - 1e10) ** 2, [[1e10]], step_size=2.0**-10)
    assert_allclose(first.values, [[[1.0]]], rtol=1e-8, atol=1e-8)
    assert_allclose(second.values, [[[[2.0]]]], atol=1e-10)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_derivative_batch_preserves_known_axes(differentiate: object) -> None:
    """Zero rows retain the supplied function's width and design variable dimensions."""

    result = differentiate(lambda rows: np.empty((rows.shape[0], 3)), np.empty((0, 2)))
    expected = (0, 3, 2) if differentiate is gradient else (0, 3, 2, 2)
    assert result.values.shape == expected
    assert result.function_values.shape == (0, 3)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_dimensional_derivatives_preserve_known_output_schema(differentiate: object) -> None:
    """A fixed design has a mathematically empty set of derivative directions."""

    result = differentiate(lambda rows: np.ones((rows.shape[0], 3)), np.empty((2, 0)))
    expected = (2, 3, 0) if differentiate is gradient else (2, 3, 0, 0)
    assert result.values.shape == expected
    assert result.values.size == 0


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_empty_batch_still_validates_steps_and_trace_switch(differentiate: object) -> None:
    """Invalid settings cannot survive merely because there are no sample rows."""

    with pytest.raises(ValueError, match="step_size"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), step_size=-1)
    with pytest.raises(TypeError, match="retain_evaluation_trace"):
        differentiate(lambda rows: rows[:, :1], np.empty((0, 2)), retain_evaluation_trace="false")


def test_empty_derivative_reuse_validates_coefficients_and_preserves_axes() -> None:
    """Validate coefficients and steps for precomputed empty matrices and preserve the declared
    output dimensions.
    """

    result = gradient_from_function_values(np.empty((0, 3)), False, [-0.5, 0.5], np.empty((0, 2)))
    assert result.shape == (0, 3, 2)
    with pytest.raises(ValueError, match="active_coefficients"):
        gradient_from_function_values(np.empty((0, 3)), False, [np.nan], np.empty((0, 2)))
    with pytest.raises(ValueError, match="step_sizes"):
        gradient_from_function_values(np.empty((0, 3)), False, [-0.5, 0.5], [[0, 0]])


@pytest.mark.parametrize(
    "name", ["gradient_relative_step", "jacobian_relative_step", "hessian_relative_step"]
)
@pytest.mark.parametrize("value", [True, 0.0, -1.0, np.inf, np.nan, 1 + 1j, [0.1]])
def test_derivative_policy_rejects_invalid_relative_controls(name: str, value: object) -> None:
    """Every reusable point-derivative control is a positive finite real scalar."""

    with pytest.raises(ValueError, match=name):
        DerivativePolicy(**{name: value})


@pytest.mark.parametrize("operation", ["path", "selection", "boundary"])
def test_undefined_cosine_distances_raise_owned_error(operation: str) -> None:
    """Undefined zero-vector geometry cannot erase paths or select invalid rows."""

    with pytest.raises(DistanceMetricError, match="cosine"):
        if operation == "path":
            sort_min_distance([[0.0], [1.0]], normalize_dimensions=False, metric="cosine")
        elif operation == "selection":
            select_max_distance(
                [[1.0]], [[0.0], [2.0]], normalize_dimensions=False, metric="cosine"
            )
        else:
            closest_points_with_different_labels([[0.0], [1.0]], [False, True], metric="cosine")


def test_normalization_cannot_silently_erase_finite_cosine_path() -> None:
    """Origin-changing normalization diagnoses newly undefined cosine vectors."""

    with pytest.raises(DistanceMetricError, match="cosine"):
        sort_min_distance([[1.0, 1.0], [2.0, 3.0]], metric="cosine")
    order, distances = sort_min_distance(
        [[1.0, 1.0], [2.0, 3.0]], normalize_dimensions=False, metric="cosine"
    )
    assert set(order) == {0, 1}
    assert np.all(np.isfinite(distances))


def test_unrepresentable_euclidean_distance_raises_owned_error() -> None:
    """Finite coordinates with overflowing separation need explicit rescaling."""

    with pytest.raises(DistanceMetricError, match="euclidean"):
        sort_min_distance([[-1e308], [1e308]], normalize_dimensions=False)


def test_bounded_path_starts_preserve_permutation_and_literal_segments() -> None:
    """One fixed starting row gives a complete analytically known line path."""

    rows = [[0.0], [3.0], [1.0], [2.0]]
    order, distances = sort_min_distance(rows, n_initial_points=1, normalize_dimensions=False)
    assert_array_equal(order, [0, 2, 3, 1])
    assert_allclose(distances, [0, 1, 1, 1], atol=1e-12)
    with pytest.raises(OverflowError, match="n_initial_points"):
        sort_min_distance(rows, resource_policy=ResourceBudgetPolicy(maximum_evaluations=20))
    bounded, _ = sort_min_distance(
        rows, n_initial_points=1, resource_policy=ResourceBudgetPolicy(maximum_evaluations=20)
    )
    assert set(bounded) == {0, 1, 2, 3}


@pytest.mark.parametrize("count", [0, 1])
def test_hit_and_run_configuration_rejects_mismatched_initial_width(count: int) -> None:
    """The same supplied initial point is invalid for empty and nonempty batches."""

    with pytest.raises(ValueError, match="initial_point"):
        point_hit_and_run_sample(
            Box([0, 0], [1, 1]),
            count,
            rng=np.random.default_rng(1),
            options=HitAndRunOptions(initial_point=[0.5]),
        )
    with pytest.raises(TypeError, match="options"):
        point_hit_and_run_sample(Box([0], [1]), count, rng=np.random.default_rng(1), options={})


def test_valid_empty_hit_and_run_does_not_advance_generator_or_invoke_predicate() -> None:
    """Empty sampling preserves its shape without random or supplied function side effects."""

    rng = np.random.default_rng(123)
    expected_rng = np.random.default_rng(123)
    result = point_hit_and_run_sample(
        Box([0, 0], [1, 1]),
        0,
        rng=rng,
        region_criterion=lambda _: pytest.fail("empty sampling called predicate"),
    )
    assert result.shape == (0, 2)
    assert_allclose(rng.random(5), expected_rng.random(5), rtol=1e-12, atol=1e-12)


def test_hit_and_run_options_own_nested_arrays_and_roundtrip_value_equality() -> None:
    """Caller mutations cannot alter an existing sampling policy or its pickle.

    An in-place value change is a mutation. Serializing the policy saves its value as bytes;
    restoring it must preserve independent copies despite later source mutations.
    """

    point = np.array([0.25, 0.75])
    variance = np.array([1.0, 2.0])
    options = HitAndRunOptions(initial_point=point, thinning_distance_options={"V": variance})
    point[:] = 99
    variance[:] = 99
    assert_allclose(options.initial_point, [0.25, 0.75], atol=1e-12)
    assert_allclose(options.thinning_distance_options["V"], [1, 2], atol=1e-12)
    restored = pickle.loads(pickle.dumps(options))
    assert restored == options
    assert not restored.initial_point.flags.writeable
    assert not restored.thinning_distance_options["V"].flags.writeable


def test_geometry_value_records_compare_exact_array_values() -> None:
    """Independent equal geometries compare as values without array truth errors."""

    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) == Ellipsoid(
        np.zeros(2), np.ones(2), np.eye(2)
    )
    assert Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)) != Ellipsoid(
        np.array([0.0, 1.0]), np.ones(2), np.eye(2)
    )
    assert convex_hull([[0.0], [1.0]]) == convex_hull([[0.0], [1.0]])


@pytest.mark.parametrize(
    "indices",
    [
        [[0, 1 + 1j, 2]],
        np.array([[0, 1 + 0j, 2]], dtype=object),
        [[0, 1.5, 2]],
        [[False, True, False]],
    ],
)
def test_triangulation_indices_reject_noninteger_raw_storage(indices: object) -> None:
    """Facet extraction rejects invalid vertices before integer conversion."""

    with pytest.raises(ValueError, match="simplex_indices"):
        find_triangulation_facets(indices)


def test_shared_triangle_edge_is_excluded_from_free_boundary() -> None:
    """Two hand-built triangles expose four outer edges and one shared edge."""

    facets, free, boundary = find_triangulation_facets([[0, 1, 2], [1, 2, 3]])
    assert {tuple(edge) for edge in facets[free]} == {(0, 1), (0, 2), (1, 3), (2, 3)}
    assert {tuple(edge) for edge in facets[~free]} == {(1, 2)}
    assert set(boundary) == {0, 1, 2, 3}


@pytest.mark.parametrize("role", ["scalar", "objective", "constraint"])
def test_grid_roles_preserve_scalar_channels_and_options(role: str) -> None:
    """One role determines supplied function interpretation and the returned grid channels."""

    marker = object()

    def callback(rows: np.ndarray, *, scale: float) -> object:
        """Return literal endpoint values in the output form for the selected supplied function
        role.
        """
        primary = scale * rows[:, 0]
        if role == "objective":
            return primary, marker
        if role == "constraint":
            return primary, rows[:, 0] - 1, marker
        return primary

    grid, data = compute_design_space_grid_value(
        callback, Box([0], [2]), number_points=3, role=role, callback_options={"scale": 2}
    )
    assert_allclose(data.function_values[:, 0], [0, 2, 4], atol=1e-12)
    if role == "constraint":
        assert isinstance(grid, tuple)
        assert_allclose(grid[1][:, -1], [-1, 0, 1], atol=1e-12)
    else:
        assert isinstance(grid, np.ndarray)
        assert_allclose(grid[:, -1], [0, 2, 4], atol=1e-12)
    if role != "scalar":
        assert data.evaluation_data is marker


@pytest.mark.parametrize("options", [{"role": "unknown"}, {"callback_options": []}])
def test_grid_invalid_role_or_options_fail_before_callback(options: dict[str, object]) -> None:
    """Grid mode and supplied function containers are checked independently of supplied function
    work.
    """

    with pytest.raises((TypeError, ValueError), match=r"role|callback_options"):
        compute_design_space_grid_value(
            lambda _: pytest.fail("invalid grid options called callback"),
            Box([0], [1]),
            number_points=1,
            **options,
        )


def test_scalar_grid_rejects_ambiguous_tuple_output() -> None:
    """Meaning of tuple output groups requires an explicit objective or constraint role."""

    with pytest.raises(ValueError, match="scalar"):
        compute_design_space_grid_value(
            lambda rows: (rows[:, 0], rows[:, 0]), Box([0], [1]), number_points=2
        )
