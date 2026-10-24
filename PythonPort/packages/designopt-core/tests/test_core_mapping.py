"""Check design mappings, mapping-result coercion, and sample-wise function evaluation.

A mapping converts design rows into performance and physical-feasibility measures. Each test
controls the supplied function and checks the returned row-aligned output groups.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    CallableMapping,
    CallableMappingOutput,
    ContinuousVariableMapping,
    DesignEvaluation,
    FixedVariableMapping,
    FunctionalDesignBatch,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingOutput,
    coerce_mapping_result,
    evaluate_samples,
)
from designopt.core.arrays import FloatArray


def test_callable_multiple_result_contract() -> None:
    mapping = CallableMapping(
        lambda sample: (np.sum(sample, axis=1), np.prod(sample, axis=1), {"ok": True}),
        parameter_mode="omit",
    )
    result = mapping.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(result.performance, [[3.0], [7.0]])
    assert_allclose(result.physical_feasibility, [[2.0], [12.0]])
    assert result.metadata == {"ok": True}


def test_callable_mapping_preserves_signed_signals_and_absent_group() -> None:
    result = CallableMapping(
        lambda rows: (np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)), None)
    ).response([[0.0], [1.0], [2.0]])
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])
    assert_allclose(result.performance[2], [2.0], atol=1e-12)
    assert result.physical_feasibility is None
    assert result.metadata is None


def test_mapping_tuple_none_preserves_an_absent_performance_channel() -> None:
    mapping = CallableMapping(lambda points: (None, np.ones((len(points), 1))))
    result = mapping.response(np.zeros((2, 1)))
    assert result.performance is None
    assert_allclose(result.physical_feasibility, [[1.0], [1.0]], atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_mapping_tuple_preserves_known_empty_channel_axes(shape: tuple[int, int]) -> None:
    samples = np.zeros((shape[0], 1))
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty(shape)))
    result = mapping.response(samples)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == shape


def test_mapping_rejects_wrong_rows_even_when_supplied_channel_has_no_columns() -> None:
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty((2, 0))))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((3, 1)))


def test_default_feasibility_repeats_for_every_design_row() -> None:
    mapping = CallableMapping(lambda designs: designs, default_feasibility=[-2.0, -3.0])
    result = mapping.response(np.array([[1.0], [2.0]]))
    assert_allclose(result.physical_feasibility, [[-2.0, -3.0], [-2.0, -3.0]])


def test_separate_feasibility_function_receives_its_parameters_and_keeps_outputs() -> None:
    mapping = CallableMapping(
        lambda designs, scale: (designs * scale, None, "performance output"),
        parameters=2.0,
        parameter_mode="single",
        feasibility_function=lambda designs, offset: (designs + offset, "feasibility output"),
        feasibility_parameters=3.0,
        feasibility_parameter_mode="single",
    )
    result = mapping.response(np.array([[1.0], [2.0]]))
    assert_allclose(result.performance, [[2.0], [4.0]])
    assert_allclose(result.physical_feasibility, [[4.0], [5.0]])
    output = cast(CallableMappingOutput, result.metadata)
    assert output.system_output == "performance output"
    assert output.physical_feasibility_output == "feasibility output"


def test_system_feasibility_output_takes_precedence_over_feasibility_function() -> None:
    result = CallableMapping(
        lambda designs: (designs, -designs),
        feasibility_function=lambda designs: np.full_like(designs, 99.0),
    ).response(np.array([[1.0], [2.0]]))
    assert_allclose(result.physical_feasibility, [[-1.0], [-2.0]])


@pytest.mark.parametrize(
    ("options", "error", "token"),
    [
        ({"system_function": None}, TypeError, "system_function"),
        ({"feasibility_function": object()}, TypeError, "feasibility_function"),
        ({"parameter_mode": "retry"}, ValueError, "parameter_mode"),
        ({"feasibility_parameter_mode": 1}, TypeError, "feasibility_parameter_mode"),
    ],
)
def test_callable_configuration_fails_at_construction(
    options: dict[str, object], error: type[Exception], token: str
) -> None:
    arguments: dict[str, object] = {"system_function": lambda sample: sample} | options
    with pytest.raises(error, match=token):
        CallableMapping(**arguments)  # type: ignore[arg-type]


def test_callback_error_propagates_unchanged() -> None:
    failure = RuntimeError("controlled mapping failure")

    def failed(_: np.ndarray) -> object:
        raise failure

    with pytest.raises(RuntimeError) as caught:
        CallableMapping(failed).response(np.array([[1.0]]))
    assert caught.value is failure


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([[1.0 + 1.0j]]),
        np.array([[np.complex128(1 + 2j)]], dtype=object),
        np.array([[np.complex128(1)]], dtype=object),
    ],
    ids=["complex-dtype", "complex-object", "zero-imaginary-object"],
)
def test_mapping_rejects_complex_results_and_defaults_before_conversion(
    invalid: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="performance"):
        CallableMapping(lambda points: invalid).response([[0.0]])
    with pytest.raises(ValueError, match="default_feasibility"):
        CallableMapping(lambda points: [[1.0]], default_feasibility=invalid).response([[0.0]])


def test_fixed_mapping_reconstructs_columns() -> None:
    mapping = CallableMapping(lambda sample: sample, parameter_mode="omit")
    fixed = FixedVariableMapping(mapping, 4, [1, 3], [10.0, 20.0])
    result = fixed.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(result.performance, [[1.0, 10.0, 2.0, 20.0], [3.0, 10.0, 4.0, 20.0]])


def test_fixed_mapping_validates_underlying_response_rows() -> None:
    class WrongRows:
        def response(self, points: FloatArray, /) -> MappingResult:
            return MappingResult([[4.0]])

    mapping = FixedVariableMapping(WrongRows(), 2, [0], [3.0])
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((2, 1)))


@pytest.mark.parametrize(
    ("dimension", "indices", "token"),
    [
        (2, [0.5], "fixed_indices"),
        (2, [True], "fixed_indices"),
        (2, [np.inf], "fixed_indices"),
        (2, [1.0 + 1.0j], "fixed_indices"),
        (True, [0], "positive integer"),
        (2.5, [0], "positive integer"),
    ],
)
def test_fixed_mapping_rejects_lossy_integer_coercions(
    dimension: object, indices: list[object], token: str
) -> None:
    with pytest.raises(ValueError, match=token):
        FixedVariableMapping(CallableMapping(lambda sample: sample), dimension, indices, [1.0])  # type: ignore[arg-type]


def test_fixed_mapping_transforms_all_related_design_data() -> None:
    mapping = FixedVariableMapping.from_mask(
        CallableMapping(lambda sample: sample),
        np.array([False, True, False, True]),
        [10.0, 20.0],
    )
    transformed = mapping.transform_design_data(
        lower_bound=[0.0, 1.0, 2.0, 3.0],
        upper_bound=[4.0, 5.0, 6.0, 7.0],
        initial_design=[0.5, 1.5, 2.5, 3.5],
        component_indices=([0, 1], [2, 3], [1, 3]),
    )
    assert_allclose(transformed.lower_bound, [0.0, 2.0])
    assert_allclose(transformed.upper_bound, [4.0, 6.0])
    assert_allclose(transformed.initial_design, [0.5, 2.5])
    assert_array_equal(transformed.component_indices[0], [0])
    assert_array_equal(transformed.component_indices[1], [1])
    assert transformed.component_indices[2].size == 0


class _MidpointConsumer:
    """Evaluate the sole functional variable at its midpoint through a response method."""

    def response(self, designs: FunctionalDesignBatch, /) -> MappingResult:
        return MappingResult(np.array([[float(design[0](0.5))] for design in designs]))


@pytest.mark.parametrize(
    "consumer",
    [lambda rows: np.array([[row[0](0.5)] for row in rows]), _MidpointConsumer()],
    ids=["callable", "response-object"],
)
def test_continuous_mapping_interpolates_each_design_row_independently(consumer: object) -> None:
    """Linear interpolation between nodes at 0 and 1 gives the mean of the two nodal values."""
    mapping = ContinuousVariableMapping(consumer, (np.array([0.0, 1.0]),))
    result = mapping.response(np.array([[0.0, 2.0], [2.0, 6.0]]))
    assert_allclose(result.performance, [[1.0], [4.0]], rtol=1e-12, atol=1e-14)


def test_continuous_mapping_setup_expands_nodes_and_components() -> None:
    def response(functional_sample: object) -> np.ndarray:
        rows = cast(list[tuple[Callable[[object], np.ndarray], ...]], functional_sample)
        return np.array([[row[0](0.5), row[1](10.0)] for row in rows], dtype=float)

    setup = ContinuousVariableMapping.from_design_spaces(
        response,
        [[0.0, 10.0], [1.0, 20.0]],
        [[-1.0, 2.0], [1.0, 4.0]],
        [0.0, 3.0],
        number_of_free_interpolation_nodes=[2, 1],
        component_indices=([0, 1], [1]),
    )
    assert_allclose(setup.functional_bounds, [[-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]])
    assert_allclose(setup.initial_design, [0.0, 0.0, 3.0])
    assert_array_equal(setup.component_indices[0], [0, 1, 2])
    assert_array_equal(setup.component_indices[1], [2])
    result = setup.mapping.response(np.array([[0.0, 2.0, 3.0]]))
    # The first variable interpolates 0 and 2 at the midpoint; the second is constant 3.
    assert_allclose(result.performance, [[1.0, 3.0]])


def test_fixed_functional_points_replace_free_nodes_and_transform_design_data() -> None:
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


def test_equal_endpoint_location_domain_accepts_one_node_and_rejects_two() -> None:
    """The one-node midpoint of the domain [2, 2] is 2, so the function is constant there."""
    setup = ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](2.0)] for row in rows]),
        [[2.0], [2.0]],
        [[0.0], [1.0]],
        [0.4],
    )
    assert_allclose(setup.mapping.parameter_points[0], [2.0])
    assert_allclose(setup.mapping.response(np.array([[0.6]])).performance, [[0.6]], atol=1e-14)
    with pytest.raises(ValueError, match="equal-endpoint"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0,
            [[2.0], [2.0]],
            [[0.0], [1.0]],
            [0.4],
            number_of_free_interpolation_nodes=2,
        )


def test_fully_fixed_functional_variable_accepts_zero_free_values() -> None:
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


@pytest.mark.parametrize("scalar", [3.0, np.float64(3.0), np.array(3.0)])
def test_surrogate_mapping_accepts_equivalent_numeric_scalars(scalar: object) -> None:
    result = SurrogateMapping(performance_model=lambda _: scalar).response(np.array([[0]]))
    assert_allclose(result.performance, [[3]], atol=1e-14)


def test_surrogate_mapping_unwraps_prediction_data_field() -> None:
    @dataclass
    class Prediction:
        mean: np.ndarray

    result = SurrogateMapping(performance_model=lambda _: Prediction(np.array([[4.0]]))).response(
        np.array([[0]])
    )
    assert_allclose(result.performance, [[4]], atol=1e-14)


@pytest.mark.parametrize("value", [-np.inf, np.inf, np.nan])
def test_surrogate_predictions_remain_finite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        SurrogateMapping(performance_model=lambda rows: [[value]]).response([[0.0]])


def test_design_outside_trusted_range_never_reaches_the_predictor_and_gets_inf() -> None:
    """The box [0, 1] admits x = 0.5 only. The model predicts 2x and refuses x = 5.

    The design x = 5 is skipped before prediction, so it gets +inf and the refusal never
    happens. The empty box [inf; -inf] sends a zero-row query, which declares one column.
    """
    queries: list[FloatArray] = []

    def model(rows: FloatArray) -> FloatArray:
        queries.append(rows.copy())
        if np.any(rows > 1.0):
            raise ValueError("outside the training range")
        return 2.0 * rows

    result = SurrogateMapping(
        performance_model=model, performance_trusted_range=np.array([[0.0], [1.0]])
    ).response(np.array([[0.5], [5.0]]))
    output = cast(SurrogateMappingOutput, result.metadata)
    assert_array_equal(result.performance, [[1.0], [np.inf]])
    assert_array_equal(queries[0], [[0.5]])
    assert_array_equal(output.performance_prediction_skipped, [False, True])
    assert output.physical_feasibility_prediction_skipped is None
    empty = SurrogateMapping(
        performance_model=model, performance_trusted_range=np.array([[np.inf], [-np.inf]])
    ).response(np.array([[0.5]]))
    assert queries[1].shape == (0, 1)
    assert_array_equal(empty.performance, [[np.inf]])
    assert cast(SurrogateMappingOutput, empty.metadata).performance_output is None
    with pytest.raises(ValueError, match="without NaN"):
        SurrogateMapping(
            performance_model=model, performance_trusted_range=np.array([[np.nan], [1.0]])
        )


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_mapping_group_has_no_columns(n_sample: int) -> None:
    result = coerce_mapping_result((np.ones((n_sample, 1)), []), n_sample)
    assert result.performance is not None and result.performance.shape == (n_sample, 1)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == (n_sample, 0)


@pytest.mark.parametrize(
    ("value", "n_sample", "expected"),
    [
        ([1.0, 2.0, 3.0], 3, [[1.0], [2.0], [3.0]]),
        ([1.0, 2.0, 3.0], 1, [[1.0, 2.0, 3.0]]),
        (4.0, 1, [[4.0]]),
    ],
    ids=["column-per-design", "row-for-one-design", "scalar-for-one-design"],
)
def test_vector_orientation_follows_the_request_size(
    value: object, n_sample: int, expected: list[list[float]]
) -> None:
    result = coerce_mapping_result(value, n_sample)
    assert_allclose(result.performance, expected, atol=1e-12)


@pytest.mark.parametrize("value", [[1.0, 2.0, 3.0], 4.0], ids=["vector", "scalar"])
def test_group_without_one_row_per_design_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2)


def test_one_entry_mapping_tuple_is_the_performance_group() -> None:
    result = coerce_mapping_result(([[1.0], [2.0]],), 2)
    assert_allclose(result.performance, [[1.0], [2.0]], atol=1e-12)
    assert result.physical_feasibility is None


def test_mapping_result_rejects_a_deficit_record() -> None:
    deficits = DesignEvaluation(np.zeros((1, 1)), np.zeros((1, 0)))
    with pytest.raises(TypeError, match="MappingResult"):
        coerce_mapping_result(deficits, 1)


@pytest.mark.parametrize(
    "value",
    [MappingResult([[1.0], [np.inf]]), ([[1.0], [np.inf]], None)],
    ids=["record", "tuple"],
)
def test_finite_mapping_result_rejects_infinity(value: object) -> None:
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2, finite=True)


def test_default_mapping_result_keeps_signed_infinity() -> None:
    result = coerce_mapping_result(([[-np.inf], [np.inf]], None), 2)
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])


def test_sample_evaluation_normalizes_vectorized_and_scalar_callables() -> None:
    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    vectorized = evaluate_samples(lambda value: np.sum(value, axis=1), samples)
    scalar = evaluate_samples(lambda value: np.sum(value), samples, vectorized=False)
    assert_allclose(vectorized, [[3.0], [7.0]])
    assert_allclose(scalar, vectorized)


@pytest.mark.parametrize("vectorized", [True, False])
def test_sample_callbacks_reject_complex_values_before_cast(vectorized: bool) -> None:
    with pytest.raises(ValueError, match="function output"):
        evaluate_samples(lambda _: np.array([[1 + 2j]]), [[0]], vectorized=vectorized)


def test_empty_per_row_evaluation_requires_schema_and_never_calls_function() -> None:
    def unexpected_call(point: FloatArray) -> object:
        raise AssertionError("empty batch must not invoke function")

    with pytest.raises(ValueError, match="output_shape"):
        evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False)
    result = evaluate_samples(
        unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=(3, 2)
    )
    assert result.shape == (0, 3, 2)
    scalar = evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=())
    assert scalar.shape == (0, 1)
    with pytest.raises(ValueError, match="output_shape"):
        evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=(-1,))
