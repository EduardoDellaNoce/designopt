"""Check numeric, mapping, sampling, and geometry boundary behavior.

Analytic solutions, explicit limits, and controlled supplied functions verify validation before
work and preservation of meaningful empty outputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from designopt.core.arrays import as_float_array, as_integer_array, as_samples, as_vector
from designopt.core.functions import evaluate_samples
from designopt.core.geometry import Box, Ellipsoid, convex_hull
from designopt.core.geometry.convex_hull import (
    find_facet_reference_point_normal,
    is_in_convex_hull_linear_programming,
    is_in_convex_hull_with_facet_normal,
)
from designopt.core.grid import compute_design_space_grid_value
from designopt.core.integrate import integrate_runge_kutta
from designopt.core.mapping import CallableMapping, ContinuousVariableMapping, SurrogateMapping
from designopt.core.numdiff import (
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)
from designopt.core.regions import (
    boundary_samples,
    closest_points_with_different_labels,
    grow_positive_label_region,
    prepare_distance_metric,
    select_max_distance,
    sort_min_distance,
)
from designopt.core.resources import ResourceBudgetPolicy
from designopt.core.sampling import (
    HitAndRunOptions,
    LatinHypercubeBackendOptions,
    full_factorial_sample,
    latin_hypercube_sample,
    point_hit_and_run_sample,
    random_sample,
)
from designopt.core.signal import low_pass_filter_first_order, spencer_smoothing
from designopt.core.validation import is_valid_component_index


@pytest.mark.parametrize("value", [1 + 2j, 1 + 0j, np.complex128(1 + 2j), np.complex128(1)])
def test_real_array_validator_rejects_complex_object_entries(value: object) -> None:
    """Reject complex object-array entries and report the supplied parameter name."""

    samples = np.array([[2, value]], dtype=object)
    with pytest.raises(ValueError, match="response"):
        as_float_array(samples, name="response", ndim=2)
    with pytest.raises(ValueError, match="design"):
        as_samples(samples, name="design", finite=False)
    with pytest.raises(ValueError, match="step"):
        as_vector(samples[0], name="step", finite=False)


def test_real_object_array_conversion_preserves_values_and_rank() -> None:
    """Real object-array values retain the established floating-point conversion."""

    result = as_float_array(np.array([[1, 2.5], [-3, 0]], dtype=object), name="response", ndim=2)
    assert_allclose(result, [[1, 2.5], [-3, 0]], atol=1e-14)
    with pytest.raises(ValueError, match="response"):
        as_float_array(np.array([1, 2.5], dtype=object), name="response", ndim=2)


def test_real_object_array_sentinels_remain_caller_owned() -> None:
    """Each caller decides whether NaN and infinity are valid unavailable-value markers."""

    samples = np.array([[np.nan, np.inf, -np.inf]], dtype=object)
    result = as_samples(samples, name="limits", finite=False)
    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    with pytest.raises(ValueError, match="limits"):
        as_samples(samples, name="limits", finite=True)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_ellipsoid_radius_is_invariant_under_uniform_scale(scale: float) -> None:
    """Center, boundary and double-axis radius retain their dimensionless meaning."""

    shape = Ellipsoid(np.zeros(2), np.full(2, scale), np.eye(2))
    samples = np.array([[0, 0], [scale, 0], [2 * scale, 0]])
    assert_allclose(shape.normalized_radius_squared(samples), [0, 1, 4], atol=1e-14)
    labels, scores = shape.classify(samples)
    assert_array_equal(labels, [True, True, False])
    assert_allclose(scores, [-1, 0, 3], atol=1e-14)


def test_rotated_anisotropic_ellipsoid_uses_local_principal_axes() -> None:
    """A rotated boundary remains a unit radius despite extreme axis magnitude."""

    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    shape = Ellipsoid(np.zeros(2), np.array([1e200, 2e200]), rotation)
    assert_allclose(shape.normalized_radius_squared([[6e199, 8e199]]), [1], rtol=1e-14)
    with pytest.raises(OverflowError, match="quadratic_form"):
        _ = shape.quadratic_form


def test_ellipsoid_centered_difference_can_exceed_physical_float_range() -> None:
    """Finite opposite-sign coordinates retain a representable dimensionless radius."""

    shape = Ellipsoid(np.array([-1e308, 0]), np.full(2, 1e308), np.eye(2))
    assert_allclose(
        shape.normalized_radius_squared([[-1e308, 0], [0, 0], [1e308, 0]]), [0, 1, 4], atol=1e-14
    )


@pytest.mark.parametrize("invalid", [[[0.9, 1.9]], [[False, True]], [[0j, 1j]], [[0, np.inf]]])
def test_facet_indices_reject_raw_noninteger_data(invalid: object) -> None:
    """Malformed facet entries cannot silently select different vertices."""

    with pytest.raises(ValueError, match="facet_indices"):
        find_facet_reference_point_normal([[0, 0], [2, 0], [0, 2]], invalid)


def test_integer_validator_checks_storage_range_before_cast() -> None:
    """Large integral inputs cannot wrap into negative indices."""

    with pytest.raises(ValueError, match="indices"):
        as_integer_array(np.array([2**63], dtype=np.uint64), name="indices")
    with pytest.raises(ValueError, match="indices"):
        as_integer_array([float(2**63)], name="indices")
    assert_array_equal(as_integer_array([0.0, 2.0], name="indices", minimum=0), [0, 2])
    assert_array_equal(
        as_integer_array(np.array([np.iinfo(np.int64).max]), name="indices"),
        [np.iinfo(np.int64).max],
    )


@pytest.mark.parametrize(
    "value,options",
    [
        (["1"], {}),
        ([False], {}),
        ([np.nan], {}),
        ([0.1], {}),
        ([1 + 0j], {}),
        ([[1]], {"ndim": 1}),
        ([-1], {"minimum": 0}),
        ([2], {"maximum": 1}),
        ([-float(2**64)], {}),
    ],
)
def test_integer_validator_rejects_raw_values_outside_declared_contract(
    value: object, options: dict[str, int]
) -> None:
    """Numeric type, rank, integral value, and inclusive bounds are checked before use."""

    with pytest.raises(ValueError, match="indices"):
        as_integer_array(value, name="indices", **options)


@pytest.mark.parametrize(
    "generators,queries,expected",
    [
        ([[0, 0], [1, 0]], [[0.5, 0], [0.5, 0.1], [2, 0]], [True, False, False]),
        ([[2, 3]], [[2, 3], [2, 3.1]], [True, False]),
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.25, 0.25, 0], [0.25, 0.25, 1]], [True, False]),
    ],
)
def test_lp_membership_supports_lower_dimensional_convex_sets(
    generators: object, queries: object, expected: list[bool]
) -> None:
    """Barycentric feasibility covers segments, coincident points, and planes."""

    labels, scores = is_in_convex_hull_linear_programming(generators, queries)
    assert_array_equal(labels, expected)
    assert_allclose(scores, np.where(expected, -1, 1), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="ambient dimension"):
        convex_hull(generators)


def test_facet_membership_is_translation_invariant_in_local_units() -> None:
    """A representable exterior offset is rejected at zero and a large origin."""

    for origin in (0.0, 1e12):
        labels, _ = is_in_convex_hull_with_facet_normal(
            [[origin], [origin + 1]],
            [[1], [-1]],
            [[origin], [origin + 0.5], [origin + 1 + 2**-11]],
        )
        assert_array_equal(labels, [True, True, False])


@pytest.mark.parametrize("counts", [[1.5, 2], [True, False], [1 + 0j, 2 + 0j], [1, np.inf]])
def test_grid_counts_reject_raw_invalid_values(counts: object) -> None:
    """Count validation precedes integer conversion or supplied function evaluation."""

    with pytest.raises(ValueError, match="number_points"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), number_points=counts
        )


def test_one_point_grid_uses_midpoint_and_preserves_fixed_coordinates() -> None:
    """Single-count slices evaluate the midpoint within the declared box."""

    _, data = compute_design_space_grid_value(
        lambda rows: np.sum(rows, axis=1),
        Box([-4, 2], [8, 6]),
        number_points=1,
        fixed_variables=[np.nan, 3],
    )
    assert_allclose(data.points_evaluated, [[2, 3]], atol=1e-14)
    assert_allclose(data.function_values, [[5]], atol=1e-14)
    with pytest.raises(ValueError, match="fixed"):
        compute_design_space_grid_value(
            lambda rows: rows[:, :1], Box([0, 0], [1, 1]), fixed_variables=[np.nan, 2]
        )


@pytest.mark.parametrize("vectorized", [True, False])
def test_sample_callbacks_reject_complex_values_before_cast(vectorized: bool) -> None:
    """Reject complex function outputs before conversion can discard their imaginary parts."""

    with pytest.raises(ValueError, match="function output"):
        evaluate_samples(lambda _: np.array([[1 + 2j]]), [[0]], vectorized=vectorized)


@pytest.mark.parametrize("differentiator", [gradient, hessian])
def test_derivative_adapters_reject_complex_callback_outputs(differentiator: object) -> None:
    """Direct calls and supplied wrapper functions both reject complex response values."""

    with pytest.raises(ValueError, match="function output"):
        differentiator(
            lambda rows: rows[:, :1], [[1]], evaluation_adapter=lambda _, rows: rows[:, :1] + 1j
        )
    with pytest.raises(ValueError, match="step_size"):
        differentiator(lambda rows: rows[:, :1], [[1]], step_size=np.array([1e-4 + 1j]))


def test_extreme_stencil_retains_linear_derivative_support() -> None:
    """Small meaningful weights on a wide stencil do not become an empty result."""

    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = gradient(
            lambda rows: rows[:, :1], [[1]], relative_points=[-1e16, 0, 1e16], step_size=1
        )
    assert_allclose(result.values, [[[1]]], rtol=1e-12)


def test_precomputed_derivative_rejects_complex_function_data() -> None:
    """The derivative reuse path applies the same raw response validation."""

    with pytest.raises(ValueError, match="function_values"):
        gradient_from_function_values([[1 + 1j], [2 + 1j]], False, [-0.5, 0.5], [[1]])
    with pytest.raises(ValueError, match="signal_step"):
        signal_derivative([0, 1, 2], np.array(1 + 1j), n_point=3)


def test_single_time_ode_returns_initial_state_without_using_callback() -> None:
    """A state-only request is useful even when the derivative is unavailable."""

    def unavailable(_: np.ndarray, __: float) -> object:
        """Raise a controlled failure when a derivative evaluation is unavailable."""
        raise RuntimeError("derivative unavailable")

    result = integrate_runge_kutta(unavailable, [2], [3, 4])
    assert_allclose(result.states, [[3, 4]], atol=1e-14)
    assert result.outputs is None


def test_single_time_ode_validates_explicit_auxiliary_request_only() -> None:
    """Requested auxiliary data is validated while an unused derivative may be NaN."""

    result = integrate_runge_kutta(
        lambda _, time: ([np.nan], [time + 1]), [2], [3], evaluate_auxiliary_outputs=True
    )
    assert_allclose(result.outputs, [[3]], atol=1e-14)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: [np.nan], [2], [3], evaluate_auxiliary_outputs=True)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: ([0], [1 + 2j]), [2], [3], evaluate_auxiliary_outputs=True)


def test_ode_auxiliary_presence_is_consistent_after_absent_initial_output() -> None:
    """An output appearing later produces a diagnostic rather than disappearing."""

    def inconsistent(_: np.ndarray, time: float) -> object:
        """Return an auxiliary output group after initially returning no output group."""
        return [1] if time == 0 else ([1], [time])

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent, [0, 0.5, 1], [0])


@pytest.mark.parametrize("boundary", ["derivative", "input"])
def test_ode_rejects_complex_numeric_boundaries(boundary: str) -> None:
    """ordinary differential equation (ODE) stage values and held inputs cannot lose imaginary
    components.
    """

    with pytest.raises(ValueError, match=r"derivative|external_input"):
        if boundary == "derivative":
            integrate_runge_kutta(lambda *_: np.array([1 + 2j]), [0, 1], [0])
        else:
            integrate_runge_kutta(lambda *_: [1], [0, 1], [0], np.array([[1 + 2j], [0j]]))


def test_vector_rk4_matches_analytic_oscillator() -> None:
    """Whole vector stages retain fourth-order accuracy for a coupled system."""

    result = integrate_runge_kutta(
        lambda state, _: [state[1], -state[0]], [0, 0.1], [1, 0], method="4thOrder"
    )
    assert_allclose(result.states[-1], [np.cos(0.1), -np.sin(0.1)], atol=9e-8)


def test_spencer_short_signal_preserves_protected_endpoints() -> None:
    """All six protected endpoint samples survive the minimum length controlled test data."""

    result = spencer_smoothing([0, 0, 1, 0, 0, 0, 2, 0, 0])
    assert_allclose(result[:3], [0, 0, 1], rtol=1e-12, atol=1e-12)
    assert_allclose(result[-3:], [2, 0, 0], rtol=1e-12, atol=1e-12)
    assert_allclose(result[3:6], [12 / 35, -9 / 35, 24 / 35], atol=1e-14)


def test_integer_constant_filter_preserves_the_signal() -> None:
    """Real floating output avoids truncating integer input recurrences."""

    assert_allclose(
        low_pass_filter_first_order(np.array([200, 200, 200]), [0, 1, 2], 2),
        [200, 200, 200],
        atol=1e-12,
    )
    assert_allclose(
        low_pass_filter_first_order(np.array([0, 5, 5]), [0, 0.1, 0.2], 0.2),
        [0, 1, 2.6],
        atol=1e-12,
    )


@pytest.mark.parametrize("metric", ["seuclidean", "mahalanobis"])
def test_singular_distance_estimation_requires_explicit_fallback(metric: str) -> None:
    """A singular population is diagnosed unless Euclidean is explicitly chosen."""

    samples = np.array([[0, 0], [1, 0], [2, 0]])
    labels = np.array([True, False, False])
    with pytest.raises(ValueError, match="singular"):
        closest_points_with_different_labels(samples, labels, metric=metric)
    expected = closest_points_with_different_labels(samples, labels)
    assert_array_equal(
        closest_points_with_different_labels(
            samples, labels, metric=metric, degenerate_distance_policy="euclidean"
        ),
        expected,
    )
    with pytest.raises(ValueError, match="singular"):
        select_max_distance(samples[:1], samples[1:], metric=metric)
    assert_array_equal(
        select_max_distance(
            samples[:1], samples[1:], metric=metric, degenerate_distance_policy="euclidean"
        ),
        [1, 0],
    )
    with pytest.raises(ValueError, match="singular"):
        sort_min_distance(samples, metric=metric)


def test_pooled_boundary_metric_is_independent_of_block_size() -> None:
    """Analytic supplied variances and pooled estimates give stable selection sets."""

    samples = np.array([[0, 0], [0, 2], [1, 0], [1.5, 2]])
    labels = np.array([True, True, False, False])
    for maximum in (1, 100):
        result = closest_points_with_different_labels(
            samples,
            labels,
            metric="seuclidean",
            distance_options={"V": [1, 4]},
            maximum_pairwise_distances=maximum,
        )
        assert_array_equal(result, [True, True, True, False])
        pooled = closest_points_with_different_labels(
            samples, labels, metric="seuclidean", maximum_pairwise_distances=maximum
        )
        assert_array_equal(pooled, [True, True, True, True])
    assert_array_equal(
        boundary_samples([[0, 0], [1, 0]], [True, False], degenerate_distance_policy="euclidean"),
        [True, True],
    )


def test_public_metric_preparation_has_analytic_pooled_scale_and_covariance() -> None:
    """Return fixed metric parameters for consumers that process one row at a time."""

    metric, options = prepare_distance_metric([[0, 0], [0, 2], [1, 0], [1.5, 2]], "seuclidean")
    assert metric == "seuclidean"
    assert_allclose(options["V"], [0.5625, 4 / 3], atol=1e-14)
    metric, options = prepare_distance_metric([[-1, 0], [1, 0], [0, -1], [0, 1]], "mahalanobis")
    assert_allclose(options["VI"], [[1.5, 0], [0, 1.5]], atol=1e-14)
    assert_allclose(
        cdist([[0, 0]], [[1, 0], [0, 2]], metric=metric, **options),
        [[np.sqrt(1.5), np.sqrt(6)]],
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "metric,options,token",
    [
        ("seuclidean", {"V": [1, 0]}, "V"),
        ("seuclidean", {"V": [1 + 1j, 2]}, "V"),
        ("mahalanobis", {"VI": [[1, 1], [0, 1]]}, "VI"),
        ("mahalanobis", {"VI": [[1, 0], [0, -1]]}, "VI"),
    ],
)
def test_distance_preparation_does_not_repair_invalid_supplied_parameters(
    metric: str, options: dict[str, object], token: str
) -> None:
    """Require valid real scales and inverse covariance; do not repair invalid values."""

    with pytest.raises(ValueError, match=token):
        prepare_distance_metric(
            [[0, 0], [1, 1]], metric, options, degenerate_distance_policy="euclidean"
        )


def test_farthest_selection_preflights_known_memory_and_work() -> None:
    """Tiny caps reject the operation before oversized known coordinate work."""

    for policy, token in (
        (ResourceBudgetPolicy(maximum_memory_estimate_bytes=24), "maximum_memory_estimate_bytes"),
        (ResourceBudgetPolicy(maximum_evaluations=1), "maximum_evaluations"),
    ):
        with pytest.raises(OverflowError, match=token):
            select_max_distance([[0, 0]], [[1, 0], [0, 1], [1, 1]], resource_policy=policy)
    query = [[0.1], [0.9], [0.5]]
    assert_array_equal(
        select_max_distance(
            [[0]],
            query,
            2,
            normalize_dimensions=False,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=256),
        ),
        [1, 2],
    )


def test_region_growth_is_invariant_to_coordinate_units() -> None:
    """Directions and labeling use the same dimensionless containing-box frame."""

    samples = np.array([[0.2, 0.3], [0.7, 0.8]])
    labels = np.array([True, False])
    base, base_labels = grow_positive_label_region(samples, labels, Box([0, 0], [1, 1]), 0.1)
    scale = np.array([1e4, 0.01])
    transformed, transformed_labels = grow_positive_label_region(
        samples * scale, labels, Box([0, 0], scale), 0.1
    )
    assert_allclose(transformed / scale, base, atol=1e-14)
    assert_array_equal(transformed_labels, base_labels)


@pytest.mark.parametrize(
    "sampler",
    [random_sample, latin_hypercube_sample, full_factorial_sample, point_hit_and_run_sample],
)
def test_samplers_contain_opposite_sign_extreme_bounds(sampler: object) -> None:
    """Finite box coordinates remain finite when a full side length overflows."""

    box = Box([-1e308, 3], [1e308, 3])
    kwargs = {} if sampler is full_factorial_sample else {"rng": np.random.default_rng(24)}
    if sampler is point_hit_and_run_sample:
        kwargs["options"] = HitAndRunOptions(burn_in_steps=2, thinning_steps=2)
    samples = sampler(box, 4, **kwargs)
    assert np.all(np.isfinite(samples))
    assert np.all(samples >= box.lower) and np.all(samples <= box.upper)
    assert_allclose(samples[:, 1], 3, atol=1e-14)
    assert np.ptp(samples[:, 0] / 1e308) > 0.01


@pytest.mark.parametrize(
    "sampler",
    [random_sample, latin_hypercube_sample, full_factorial_sample, point_hit_and_run_sample],
)
def test_samplers_reject_tiny_known_array_budget(sampler: object) -> None:
    """All sampler families enforce a caller's limit for known array-allocation estimates."""

    kwargs = {} if sampler is full_factorial_sample else {"rng": np.random.default_rng(5)}
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sampler(
            Box([0], [1]),
            4,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=8),
            **kwargs,
        )


def test_rejection_sampling_enforces_total_candidate_budget() -> None:
    """Work limits bound rejected batches independently of requested acceptance."""

    for sampler in (random_sample, latin_hypercube_sample):
        with pytest.raises(OverflowError, match="maximum_evaluations"):
            sampler(
                Box([0], [1]),
                2,
                rng=np.random.default_rng(5),
                region_criterion=lambda rows: np.zeros(rows.shape[0], dtype=bool),
                resource_policy=ResourceBudgetPolicy(maximum_evaluations=3),
            )


def test_native_random_cd_latin_backend_preserves_strata() -> None:
    """SciPy randomized coordinate descent preserves one point in each equal coordinate interval."""

    samples = latin_hypercube_sample(
        Box([0, 0], [1, 1]),
        12,
        rng=np.random.default_rng(7),
        backend_options=LatinHypercubeBackendOptions(criterion="maximin", iterations=2),
    )
    for dimension in range(2):
        assert_array_equal(np.sort(np.floor(12 * samples[:, dimension]).astype(int)), np.arange(12))


@pytest.mark.parametrize("scalar", [3.0, np.float64(3.0), np.array(3.0)])
def test_surrogate_mapping_accepts_equivalent_numeric_scalars(scalar: object) -> None:
    """Keep numeric results as values instead of treating their ``mean`` methods as prediction
    data.
    """

    result = SurrogateMapping(performance_model=lambda _: scalar).response(np.array([[0]]))
    assert_allclose(result.performance, [[3]], atol=1e-14)


def test_surrogate_mapping_unwraps_prediction_data_field() -> None:
    """Extract the ``mean`` data field from a structured prediction result."""

    @dataclass
    class Prediction:
        """Store a prediction controlled test data with a ``mean`` data field."""

        mean: np.ndarray

    result = SurrogateMapping(performance_model=lambda _: Prediction(np.array([[4.0]]))).response(
        np.array([[0]])
    )
    assert_allclose(result.performance, [[4]], atol=1e-14)


def test_fixed_functional_points_replace_free_nodes_and_transform_design_data() -> None:
    """A fixed midpoint removes its independent value while remaining in the curve."""

    setup = ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](0.5)] for row in rows]),
        [[0], [1]],
        [[0], [1]],
        [0.2],
        component_indices=([0],),
        number_of_free_interpolation_nodes=3,
        fixed_point_locations=[[0.5], [0.5]],
        fixed_point_values=[[0.8], [0.8]],
    )
    assert_allclose(setup.functional_bounds, [[0, 0], [1, 1]], atol=1e-14)
    assert_allclose(setup.initial_design, [0.2, 0.2], atol=1e-14)
    assert_array_equal(setup.component_indices[0], [0, 1])
    assert_allclose(setup.mapping.response(np.array([[0.1, 0.3]])).performance, [[0.8]], atol=1e-14)
    with pytest.raises(ValueError, match="contradictory"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0,
            [[0], [1]],
            [[0], [1]],
            [0.2],
            fixed_point_locations=[[0.5], [0.5]],
            fixed_point_values=[[0.8], [0.7]],
        )


def test_fully_fixed_functional_variable_accepts_zero_free_values() -> None:
    """A fixed single support yields a constant function and an empty design row."""

    setup = ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](0.7)] for row in rows]),
        [[0], [1]],
        [[0], [1]],
        [0.2],
        fixed_point_locations=[[0.5]],
        fixed_point_values=[[0.8]],
    )
    result = setup.mapping.response(np.empty((1, 0)))
    assert_allclose(result.performance, [[0.8]], atol=1e-14)
    assert setup.initial_design.size == 0


def test_callback_inner_errors_propagate_through_native_output_adapter() -> None:
    """Arbitrary user errors survive array/tuple output inspection unchanged."""

    class CallbackError(RuntimeError):
        """Identify the controlled exception raised inside the supplied function."""

    def failed(_: np.ndarray) -> object:
        """Raise the controlled exception inside the supplied function."""
        raise CallbackError("owned failure")

    with pytest.raises(CallbackError):
        CallableMapping(failed).response(np.array([[1]]))
    result = CallableMapping(lambda rows: (rows[:, :1] * 2, None)).response(np.array([[3]]))
    assert_allclose(result.performance, [[6]], atol=1e-14)
    assert result.physical_feasibility is None


def test_partition_validator_rejects_empty_component_groups() -> None:
    """A complete partition cannot contain a structurally empty component."""

    valid, _ = is_valid_component_index([[0], []], n_dimension=1)
    assert not valid


def test_partition_validation_diagnoses_large_missing_domain_without_full_allocation() -> None:
    """An impossible complete partition is rejected without expanding its domain."""

    valid, _ = is_valid_component_index([[0]], n_dimension=10**15)
    assert not valid


def test_gradient_preflights_stencil_work_and_memory() -> None:
    """Differentiation enforces explicit known-work caps before user evaluation."""

    def unavailable(_: np.ndarray) -> object:
        """Raise if a request rejected by resource limits still evaluates the supplied function."""
        raise RuntimeError("callback unavailable")

    for policy, token in (
        (ResourceBudgetPolicy(maximum_evaluations=1), "maximum_evaluations"),
        (ResourceBudgetPolicy(maximum_memory_estimate_bytes=8), "maximum_memory_estimate_bytes"),
    ):
        with pytest.raises(OverflowError, match=token):
            gradient(unavailable, [[0, 1]], resource_policy=policy)


def test_functional_setup_preflights_large_node_count() -> None:
    """An oversized interpolation grid is rejected before constructing it."""

    with pytest.raises(OverflowError, match="maximum_samples"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0,
            [[0], [1]],
            [[0], [1]],
            [0.5],
            number_of_free_interpolation_nodes=10**12,
        )


def test_functional_batch_support_preparation_preserves_each_curve() -> None:
    """Shared nodal locations keep independent design-row values and fixed constraints."""

    mapping = ContinuousVariableMapping(
        lambda rows: np.array([[row[0](0.5)] for row in rows]),
        (np.array([0, 1]),),
    )
    result = mapping.response(np.array([[0, 2], [2, 4]]))
    assert_allclose(result.performance, [[1], [3]], atol=1e-14)


def test_one_point_initialization_scan_uses_ray_midpoint() -> None:
    """The sole initialization scan can find a feasible point halfway along its ray."""

    from designopt.core.sampling import _initial_point

    class ControlledGenerator(np.random.Generator):
        """Provide controlled random candidates for sampler initialization."""

        def random(self, size: object = None, **_: object) -> np.ndarray:
            """Place the fallback candidate at the lower bound."""
            return np.zeros(size)

        def integers(self, *args: object, size: object = None, **_: object) -> np.ndarray:
            """Select the one controlled fallback start."""
            return np.zeros(size, dtype=int)

        def normal(self, *, size: object, **_: object) -> np.ndarray:
            """Give the single ray a positive direction."""
            return np.ones(size)

    options = HitAndRunOptions(
        initial_point=np.array([0.25]),
        initial_random_draws=1,
        initial_line_scans=1,
        initial_line_scan_grid_points=1,
    )
    result = _initial_point(
        Box([0], [1]),
        lambda rows: np.abs(rows[:, 0] - 0.5) < 1e-12,
        ControlledGenerator(np.random.PCG64(1)),
        options,
    )
    assert_allclose(result, [0.5], atol=1e-14)
