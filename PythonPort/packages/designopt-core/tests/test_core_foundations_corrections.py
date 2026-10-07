"""Check typed configuration evidence and corrected numerical foundation behavior.

Small models and analytic functions expose type-dependent responses, derivative cancellation,
and geometry. Explicit budgets check known storage independently of machine speed.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
import pickle
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core.configuration import capture_configuration, configuration_status
from designopt.core.geometry.ellipsoid import Ellipsoid
from designopt.core.integrate import integrate_runge_kutta
from designopt.core.metrics.classification import confusion_matrix
from designopt.core.numdiff import (
    _weighted_derivative,
    gradient,
    gradient_from_function_values,
    hessian,
    signal_derivative,
)
from designopt.core.regions import sort_min_distance
from designopt.core.resources import ResourceBudgetPolicy


@dataclass(frozen=True)
class _ModeA:
    """Store one mode coefficient in the first concrete record type."""

    coefficient: int


@dataclass(frozen=True)
class _ModeB:
    """Store the same field in a different concrete record type."""

    coefficient: int


class _TypedModel:
    """Select a response from the declared value and key types."""

    def __init__(self, mode: object) -> None:
        """Retain the controlled mode and declare its initial type signature."""
        self.mode = mode
        self.expected_kind = self._kind()

    def _kind(self) -> tuple[str, str]:
        """Describe the value type and, for mappings, the controlled key type."""
        key_kind = (
            type(next(iter(self.mode))).__qualname__ if isinstance(self.mode, Mapping) else ""
        )
        return type(self.mode).__qualname__, key_kind

    def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
        """Declare every configurable value that controls the response."""
        return {"mode": self.mode, "expected_kind": self.expected_kind}, True

    def response(self, samples: np.ndarray) -> np.ndarray:
        """Add two for the original type signature and five for a replacement."""
        return samples + (2.0 if self._kind() == self.expected_kind else 5.0)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (True, 1),
        (1, 1.0),
        ([1], (1,)),
        (_ModeA(1), _ModeB(1)),
        (np.int32(1), np.int64(1)),
        ({True: "mode"}, {1: "mode"}),
    ],
)
def test_changed_input_type_invalidates_a_changed_declared_response(
    before: object, after: object
) -> None:
    """Type replacements that change the response also mark retained input evidence stale."""
    model = _TypedModel(before)
    producing = capture_configuration(model)
    assert_allclose(model.response(np.array([[1.0]])), [[3.0]], atol=1e-12)
    model.mode = after
    assert_allclose(model.response(np.array([[1.0]])), [[6.0]], atol=1e-12)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["inputs_changed"]
    assert status["results_are_stale"]


def test_matching_typed_values_and_reordered_mapping_keep_verified_evidence() -> None:
    """Independent equal values match; dictionary insertion order has no input meaning."""
    producing = capture_configuration({"mode": _ModeA(1), "values": [1, np.float32(2)]})
    current = capture_configuration({"values": [1, np.float32(2)], "mode": _ModeA(1)})
    status = configuration_status(current, producing)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]


def test_deep_mapping_capture_reports_unverifiable_evidence() -> None:
    """A bounded traversal returns incomplete evidence instead of failing on a key sentinel."""
    value: object = 1
    for _ in range(20):
        value = {"nested": value}
    captured = capture_configuration(value)
    assert not captured[1]
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_recreated_frozen_class_invalidates_a_type_dependent_response() -> None:
    """Identical class names cannot certify identical type-dependent behavior."""

    def make_mode() -> type:
        """Make a new concrete class with the same name and declared fields."""

        @dataclass(frozen=True)
        class Mode:
            """Store one controlled mode coefficient."""

            coefficient: int

        return Mode

    original_type = make_mode()
    original = original_type(1)
    replacement = make_mode()(1)

    def response(mode: object) -> float:
        """Select a different response for a different concrete class."""
        return 3.0 if type(mode) is original_type else 6.0

    producing = capture_configuration(original)
    assert_allclose(response(original), 3.0, atol=1e-12)
    assert_allclose(response(replacement), 6.0, atol=1e-12)
    status = configuration_status(capture_configuration(replacement), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_capture_pickle_keeps_local_type_identity_and_owned_values() -> None:
    """Serialized captures contain descriptions and keep verified local equality."""
    value = {"mode": _ModeA(1), "values": [1.0, 2.0]}
    producing = pickle.loads(pickle.dumps(capture_configuration(value)))
    assert configuration_status(capture_configuration(value), producing)["provenance_verifiable"]
    value["values"][0] = 4.0
    assert configuration_status(capture_configuration(value), producing)["results_are_stale"]


def test_nan_mapping_keys_keep_ambiguous_evidence_unverifiable() -> None:
    """Distinct NaN keys cannot collapse into verified matching input evidence."""
    first_nan, second_nan = float("nan"), float("nan")
    value = {first_nan: 3.0, second_nan: 7.0}
    producing = capture_configuration(value)
    assert_allclose(sum(value.values()), 10.0, atol=1e-12)
    value[first_nan] = 30.0
    assert_allclose(sum(value.values()), 37.0, atol=1e-12)
    status = configuration_status(capture_configuration(value), producing)
    assert not status["provenance_verifiable"]
    assert not status["inputs_match"]


@pytest.mark.parametrize("make_scalar", [float, np.float16, np.float32, np.float64])
def test_signed_nan_change_invalidates_a_declared_response(make_scalar: type) -> None:
    """A NaN sign can change the response while the concrete input type stays the same."""

    class Model:
        """Declare the scalar mode and use its sign for a response."""

        def __init__(self) -> None:
            """Store the controlled positive NaN mode."""
            self.mode = make_scalar(math.nan)

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            """Declare the complete response input."""
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Return the sign that the declared input selects."""
            return math.copysign(1.0, self.mode)

    model = Model()
    producing = capture_configuration(model)
    assert_allclose(model.response(), 1.0, atol=1e-12)
    model.mode = -model.mode
    assert_allclose(model.response(), -1.0, atol=1e-12)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_nan_payload_change_invalidates_declared_binary_response_inputs() -> None:
    """Distinct stored NaN payloads can control a declared response."""

    class Model:
        """Declare a float32 mode and expose its selected binary payload."""

        def __init__(self) -> None:
            """Store a quiet NaN with the controlled first payload."""
            self.mode = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            """Declare the complete response input."""
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Return the input's binary payload as an exactly representable integer."""
            return float(np.asarray(self.mode).view(np.uint32))

    model = Model()
    producing = capture_configuration(model)
    assert_allclose(model.response(), 2_143_289_345.0, rtol=0.0, atol=0.1)
    model.mode = np.array([0x7FC00002], dtype=np.uint32).view(np.float32)[0]
    assert_allclose(model.response(), 2_143_289_346.0, rtol=0.0, atol=0.1)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_undeclared_scalar_and_container_state_remains_unverifiable() -> None:
    """A builtin value does not expose an opaque subclass's extra response state."""

    class Scalar(int):
        """Allow extra instance state beside the integer value."""

    class Container(list):
        """Allow extra instance state beside the list entries."""

    class NumpyScalar(np.float64):
        """Allow extra instance state beside the NumPy scalar value."""

    class NumpyArray(np.ndarray):
        """Allow extra instance state beside the NumPy array entries."""

    values = (
        Scalar(1),
        Container([1]),
        OrderedDict(mode=1),
        NumpyScalar(1.0),
        np.array([1.0]).view(NumpyArray),
    )
    for value in values:
        value.offset = 2.0
        producing = capture_configuration(value)
        assert_allclose(value.offset, 2.0, atol=1e-12)
        value.offset = 5.0
        assert_allclose(value.offset, 5.0, atol=1e-12)
        status = configuration_status(capture_configuration(value), producing)
        assert not status["provenance_verifiable"]
        assert not status["inputs_changed"]


def test_declared_scalar_subclass_state_can_be_verified() -> None:
    """An explicit declaration can identify a subclass's additional response inputs."""

    class Scalar(int):
        """Declare both the integer value and its response offset."""

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            """Expose the complete controlled response configuration."""
            return {"value": int(self), "offset": self.offset}, True

    value = Scalar(1)
    value.offset = 2.0
    producing = capture_configuration(value)
    value.offset = 5.0
    status = configuration_status(capture_configuration(value), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_declared_mapping_key_with_unhashable_description_remains_unverifiable() -> None:
    """A supported scalar subclass declaration cannot cause a canonical-key type error."""

    class Scalar(int):
        """Declare a scalar value as mapping-valued evidence."""

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            """Expose the controlled integer value."""
            return {"value": int(self)}, True

    captured = capture_configuration({Scalar(1): 3.0})
    assert not configuration_status(captured, captured)["provenance_verifiable"]


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_irregular_signal_intervals_are_rejected_after_translation(origin: float) -> None:
    """Changing the coordinate origin cannot admit a doubled interval."""
    with pytest.raises(ValueError, match="coordinate vector"):
        signal_derivative([0, 1, 3, 4, 5], origin + np.array([0, 1, 3, 4, 5]), n_point=3)


@pytest.mark.parametrize("origin", [0.0, 1e15])
def test_uniform_translated_signal_retains_the_affine_derivative(origin: float) -> None:
    """A representable uniform translation preserves the manually known slope of three."""
    coordinates = origin + np.arange(5, dtype=np.float64)
    result = signal_derivative([2, 5, 8, 11, 14], coordinates, n_point=3)
    assert_allclose(result, [3, 3, 3, 3, 3], rtol=1e-12, atol=1e-12)


def test_independent_ode_results_compare_as_trajectory_values() -> None:
    """Equal integrated trajectories compare normally; a changed initial state differs."""

    def equation(state: np.ndarray, time: float) -> np.ndarray:
        """Return the constant state rate of one."""
        return np.ones_like(state)

    first = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    same = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    different = integrate_runge_kutta(equation, [0, 0.5, 1], [3])
    assert_allclose(first.states[:, 0], [2, 2.5, 3], atol=1e-12)
    assert first == same
    assert first != different


def test_independent_confusion_results_compare_classification_values() -> None:
    """Equal classifications compare normally; a changed prediction differs."""
    first = confusion_matrix([1, 0, 1, 0], [1, 1, 0, 0])
    same = confusion_matrix([True, False, True, False], [True, True, False, False])
    different = confusion_matrix([1, 0, 1, 0], [1, 0, 0, 0])
    assert first.true_positive_count == 1
    assert first.false_positive_count == 1
    assert first == same
    assert first != different


@pytest.mark.parametrize("rotation", [np.diag([1.000004, 1]), [[1, 1e-6], [0, 1]]])
def test_ellipsoid_rejects_scaled_or_sheared_rotation(rotation: object) -> None:
    """Material scale or shear must not enter an orthonormal ellipsoid frame."""
    with pytest.raises(ValueError, match="rotation"):
        Ellipsoid(np.zeros(2), np.ones(2), rotation)


def test_valid_rotated_ellipsoid_keeps_boundary_and_interior_geometry() -> None:
    """A quarter-turn maps the length-two local axis to the world y direction."""
    ellipsoid = Ellipsoid(np.array([1.0, 2.0]), np.array([2.0, 1.0]), [[0, -1], [1, 0]])
    inside, score = ellipsoid.classify([[1, 4], [1, 3.999998], [1, 4.2]])
    assert_array_equal(inside, [True, True, False])
    assert_allclose(score[[0, 2]], [0, 0.21], atol=1e-12)
    assert score[1] < 0


@pytest.mark.parametrize("normalize", [True, False])
def test_path_budget_rejects_aggregate_storage_and_admits_a_complete_path(normalize: bool) -> None:
    """A limit smaller than coordinates plus distances rejects the operation."""
    points = [[0.0], [3.0], [1.0], [2.0]]
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sort_min_distance(
            points,
            n_initial_points=1,
            normalize_dimensions=normalize,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=130),
        )
    order, distance = sort_min_distance(
        points,
        n_initial_points=1,
        normalize_dimensions=normalize,
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=2_000),
    )
    assert_array_equal(order, [0, 2, 3, 1])
    assert_allclose(distance, [0, 1 / 3, 1 / 3, 1 / 3] if normalize else [0, 1, 1, 1], atol=1e-12)


def test_single_point_path_also_obeys_its_output_budget() -> None:
    """The short path still retains coordinates and two returned arrays."""
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sort_min_distance(
            [[1.0]], resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=8)
        )


def test_single_wide_point_obeys_the_coordinate_validation_budget() -> None:
    """A single point still requires known coordinate-validation work."""
    rows = np.ones((1, 1_000))
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sort_min_distance(
            rows, resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=8_500)
        )
    order, distances = sort_min_distance(
        rows, resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=12_000)
    )
    assert_array_equal(order, [0])
    assert_allclose(distances, [0.0], atol=1e-12)


def test_path_budget_includes_distance_validation_before_traversal() -> None:
    """A matrix that fits alone cannot bypass the validation-mask allocation peak."""
    rows = np.arange(128, dtype=np.float64)[:, None]
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sort_min_distance(
            rows,
            n_initial_points=1,
            normalize_dimensions=False,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=150_000),
        )
    order, distances = sort_min_distance(
        rows,
        n_initial_points=1,
        normalize_dimensions=False,
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=200_000),
    )
    assert set(order) == set(range(128))
    assert_allclose(distances[1:], 1.0, atol=1e-12)


def test_wide_path_coordinates_cannot_bypass_the_combined_budget() -> None:
    """Coordinate validation can be the known allocation peak for a wide point matrix."""
    rows = np.repeat(np.array([[0.0], [1.0], [2.0]]), 1_000, axis=1)
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        sort_min_distance(
            rows,
            n_initial_points=1,
            normalize_dimensions=False,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=26_000),
        )
    order, distances = sort_min_distance(
        rows,
        n_initial_points=1,
        normalize_dimensions=False,
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=40_000),
    )
    assert set(order) == {0, 1, 2}
    assert_allclose(distances[1:], np.sqrt(1_000.0), atol=1e-12)


@pytest.mark.parametrize("retain_trace", [True, False])
def test_large_finite_constant_has_zero_axial_and_mixed_derivatives(retain_trace: bool) -> None:
    """A constant response has zero first and second derivatives at every controlled point."""

    def constant(points: np.ndarray) -> np.ndarray:
        """Return large positive and negative finite constants as separate outputs."""
        return np.full((len(points), 2), 1e308) * np.array([1.0, -1.0])

    first = gradient(
        constant,
        [[0.0, 0.0]],
        step_size=1.0,
        relative_points=(0, 1, 2),
        retain_evaluation_trace=retain_trace,
    )
    second = hessian(constant, [[0.0, 0.0]], step_size=1.0, retain_evaluation_trace=retain_trace)
    assert_allclose(first.values, np.zeros((1, 2, 2)), atol=1e-12)
    assert_allclose(second.values, np.zeros((1, 2, 2, 2)), atol=1e-12)
    assert_allclose(second.gradient_values, np.zeros((1, 2, 2)), atol=1e-12)


def test_large_constant_signal_has_zero_derivatives() -> None:
    """Shifted endpoint stencils also cancel a constant finite response."""
    result = signal_derivative(np.full(7, 1e308), derivative_order=2)
    assert_allclose(result, np.zeros(7), atol=1e-12)


def test_weighted_derivative_scales_opposite_extreme_responses_before_cancellation() -> None:
    """An overflowing raw subtraction can still produce a finite derivative after scaling."""
    result = _weighted_derivative(np.array([[-1e308], [1e308]]), np.array([-0.5, 0.5]), (1e308,))
    assert_allclose(result, [1.0], rtol=1e-12, atol=1e-12)


def test_large_steps_preserve_a_finite_quadratic_hessian() -> None:
    """Scaling before dividing by two large steps recovers the analytic curvature of 0.02."""

    def quadratic(points: np.ndarray) -> np.ndarray:
        """Evaluate a quadratic whose value and step are individually representable."""
        return 1e308 * (points[:, 0] / 1e155) ** 2

    result = hessian(quadratic, [[0.0]], step_size=1e155)
    assert_allclose(result.values, [[[[0.02]]]], rtol=1e-12, atol=1e-12)


def test_reused_nonzero_sum_weights_keep_the_constant_contribution() -> None:
    """Supplied general weights retain their literal weighted value instead of being centered."""
    result = gradient_from_function_values([[2.0], [3.0]], False, [1.0, 2.0], [[1.0]])
    assert_allclose(result, [[[8.0]]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("values", "weights", "step", "expected"),
    [
        ([1e308, 1e308], [-1.0, 1.0 + 1e-15], 1.0, 1.1102230246251566e293),
        ([0.0, 1e308], [1e308, 1e-308], 1.0, 1.0),
        ([1e308, 1e308], [2.0, -2.0], 1.0, 0.0),
        ([1e-308, 1e-308], [0.5, 0.5], 1e-308, 1.0),
        ([1e308, 0.0], [1e308, 0.0], 1e308, 1e308),
        ([1e308, 1e308, 1e308], [2.0, -2.0, 1e-308], 1.0, 1.0),
    ],
)
def test_supplied_weights_preserve_small_and_cancelling_contributions(
    values: list[float], weights: list[float], step: float, expected: float
) -> None:
    """Literal supplied weights keep finite derivatives across extreme response scales."""
    result = gradient_from_function_values(np.array(values)[:, None], False, weights, [[step]])
    assert_allclose(result, [[[expected]]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_zero_output_width_preserves_derivative_dimensions(differentiate: object) -> None:
    """A callback with no output channels still returns the declared derivative axes."""
    result = differentiate(lambda rows: np.empty((len(rows), 0)), [[0.0, 0.0]], step_size=1.0)
    expected = (1, 0, 2) if differentiate is gradient else (1, 0, 2, 2)
    assert result.values.shape == expected


@pytest.mark.parametrize("differentiate", [gradient, hessian])
def test_unrepresentable_derivative_reports_a_controlled_range_error(differentiate: object) -> None:
    """Finite callback values cannot certify a derivative outside floating-point range."""

    def finite_step(points: np.ndarray) -> np.ndarray:
        """Return a large finite change across the origin."""
        return np.where(points[:, 0] < 0.0, -1e308, 1e308)

    with pytest.raises(OverflowError, match="derivative"):
        differentiate(finite_step, [[0.0]], step_size=0.1)
