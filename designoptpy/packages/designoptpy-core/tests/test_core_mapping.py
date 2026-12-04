# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check design mappings, mapping-result coercion, and sample-wise function evaluation."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, dataclass
from typing import Never, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import PchipInterpolator

from designoptpy.core import (
    CallableMapping,
    CallableMappingMetadata,
    ContinuousMappingSetup,
    ContinuousVariableMapping,
    DesignEvaluation,
    FixedVariableMapping,
    FunctionalDesignBatch,
    MappingResult,
    SurrogateMapping,
    SurrogateMappingMetadata,
    coerce_mapping_result,
    evaluate_samples,
)
from designoptpy.core.arrays import FloatArray


def test_callable_multiple_result_contract() -> None:
    """A three-entry mapping tuple keeps performance, feasibility, and metadata."""
    mapping = CallableMapping(
        lambda sample: (np.sum(sample, axis=1), np.prod(sample, axis=1), {"ok": True}),
        parameter_mode="omit",
    )
    result = mapping.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    # Row sums are 3 and 7; row products are 2 and 12.
    assert_allclose(result.performance, [[3.0], [7.0]])
    assert_allclose(result.physical_feasibility, [[2.0], [12.0]])
    assert result.metadata == {"ok": True}


def test_callable_mapping_preserves_signed_signals_and_absent_group() -> None:
    """A callable mapping keeps signed infinity and an absent feasibility group."""
    result = CallableMapping(
        lambda rows: (np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)), None)
    ).response([[0.0], [1.0], [2.0]])
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])
    assert_allclose(result.performance[2], [2.0], atol=1e-12)
    assert result.physical_feasibility is None
    assert result.metadata is None


def test_mapping_tuple_none_preserves_an_absent_performance_output() -> None:
    """A None performance entry stays absent and keeps the feasibility rows."""
    mapping = CallableMapping(lambda points: (None, np.ones((len(points), 1))))
    result = mapping.response(np.zeros((2, 1)))
    assert result.performance is None
    assert_allclose(result.physical_feasibility, [[1.0], [1.0]], atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_mapping_tuple_preserves_known_empty_output_axes(shape: tuple[int, int]) -> None:
    """Known empty mapping outputs keep their declared row and column axes."""
    samples = np.zeros((shape[0], 1))
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty(shape)))
    result = mapping.response(samples)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == shape


def test_mapping_rejects_wrong_rows_even_when_supplied_output_has_no_columns() -> None:
    """A zero-column output with the wrong row count is rejected."""
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty((2, 0))))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((3, 1)))


def test_default_feasibility_repeats_for_every_design_row() -> None:
    """Default feasibility vectors repeat for every requested design."""
    # The vector [-2, -3] holds two feasibility measures, not two design rows.
    mapping = CallableMapping(lambda designs: designs, default_feasibility=[-2.0, -3.0])
    result = mapping.response(np.array([[1.0], [2.0]]))
    assert_allclose(result.physical_feasibility, [[-2.0, -3.0], [-2.0, -3.0]])


def test_separate_feasibility_function_receives_its_parameters_and_keeps_outputs() -> None:
    """A separate feasibility callback keeps its parameters and its own metadata."""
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
    output = cast(CallableMappingMetadata, result.metadata)
    assert output.system_function_metadata == "performance output"
    assert output.physical_feasibility_function_metadata == "feasibility output"


def test_system_feasibility_output_takes_precedence_over_feasibility_function() -> None:
    """System feasibility output overrides the separate feasibility callback."""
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
    """Invalid callback and parameter-mode controls fail at construction."""
    arguments: dict[str, object] = {"system_function": lambda sample: sample} | options
    with pytest.raises(error, match=token):
        CallableMapping(**arguments)  # type: ignore[arg-type]


def test_callback_error_propagates_unchanged() -> None:
    """A callback error propagates as the same exception object."""
    failure = RuntimeError("controlled mapping failure")

    def failed(_: np.ndarray) -> Never:
        """Raise the captured callback exception."""
        raise failure

    with pytest.raises(RuntimeError) as caught:
        CallableMapping(failed).response(np.array([[1.0]]))
    # A wrapper exception would hide the failure object of the caller.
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
    """Complex results and defaults fail before real conversion, also with zero imaginary part."""
    with pytest.raises(ValueError, match="performance"):
        CallableMapping(lambda points: invalid).response([[0.0]])
    with pytest.raises(ValueError, match="default_feasibility"):
        CallableMapping(lambda points: [[1.0]], default_feasibility=invalid).response([[0.0]])


def test_fixed_mapping_reconstructs_columns() -> None:
    """A fixed-variable mapping inserts the fixed values at their original columns."""
    mapping = CallableMapping(lambda sample: sample, parameter_mode="omit")
    fixed = FixedVariableMapping(mapping, 4, [1, 3], [10.0, 20.0])
    result = fixed.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(result.performance, [[1.0, 10.0, 2.0, 20.0], [3.0, 10.0, 4.0, 20.0]])


def test_fixed_mapping_keeps_its_validated_columns_after_input_changes() -> None:
    """A fixed-variable mapping keeps its checked columns after the caller changes its inputs."""
    indices = np.array([1, 3])
    values = np.array([10.0, 20.0])
    fixed = FixedVariableMapping(
        CallableMapping(lambda sample: sample, parameter_mode="omit"), 4, indices, values
    )
    # The mapping holds copies, so these writes must not change it.
    indices[0] = 0
    values[0] = -1.0
    assert_array_equal(fixed.free_indices, [0, 2])
    assert_allclose(fixed.expand(np.array([[1.0, 2.0]])), [[1.0, 10.0, 2.0, 20.0]])
    with pytest.raises(FrozenInstanceError):
        fixed.n_dimension = 3  # type: ignore[misc]


def test_restored_fixed_mapping_keeps_read_only_vectors_and_its_columns() -> None:
    """A pickled fixed-variable mapping keeps read-only vectors and its free columns."""
    original = FixedVariableMapping(CallableMapping(np.sum, parameter_mode="omit"), 3, [1], [10.0])
    # Pickle restores NumPy arrays as writable; a write would leave free_indices stale.
    restored = pickle.loads(pickle.dumps(original))
    with pytest.raises(ValueError, match="read-only"):
        cast(np.ndarray, restored.fixed_indices)[0] = 0
    with pytest.raises(ValueError, match="read-only"):
        cast(np.ndarray, restored.fixed_values)[0] = -1.0
    assert_array_equal(restored.free_indices, [0, 2])
    assert_array_equal(restored.expand([[1.0, 2.0]]), [[1.0, 10.0, 2.0]])


def test_fixed_mapping_validates_underlying_response_rows() -> None:
    """A fixed-variable mapping rejects an underlying result with too few rows."""

    class WrongRows:
        """Return an undersized response to exercise fixed-variable wrapper row checks."""

        def response(self, points: FloatArray, /) -> MappingResult:
            """Return one performance row for any design count."""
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
    dimension: int | float | bool, indices: list[int | float | bool | complex], token: str
) -> None:
    """Fixed mapping setup rejects lossy index and dimension coercions."""
    with pytest.raises(ValueError, match=token):
        FixedVariableMapping(CallableMapping(lambda sample: sample), dimension, indices, [1.0])  # type: ignore[arg-type]


def test_fixed_mapping_transforms_all_related_design_data() -> None:
    """Fixed-column removal maps bounds, start, and components to the free columns."""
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
    # Free columns 0 and 2 become positions 0 and 1; component [1, 3] has no free column.
    assert_array_equal(transformed.component_indices[0], [0])
    assert_array_equal(transformed.component_indices[1], [1])
    assert transformed.component_indices[2].size == 0


class _MidpointConsumer:
    """Evaluate the sole functional variable at its midpoint through a response method."""

    def response(self, designs: FunctionalDesignBatch, /) -> MappingResult:
        """Evaluate the first functional variable at 0.5 in every design."""
        return MappingResult(np.array([[float(design[0](0.5))] for design in designs]))


@pytest.mark.parametrize(
    "consumer",
    [lambda rows: np.array([[row[0](0.5)] for row in rows]), _MidpointConsumer()],
    ids=["callable", "response-object"],
)
def test_continuous_mapping_interpolates_each_design_row_independently(
    consumer: Callable[[FunctionalDesignBatch], np.ndarray] | _MidpointConsumer,
) -> None:
    """Functional interpolation uses the nodal values of each design row only."""
    mapping = ContinuousVariableMapping(consumer, (np.array([0.0, 1.0]),))
    result = mapping.response(np.array([[0.0, 2.0], [2.0, 6.0]]))
    # Linear interpolation at 0.5 gives the mean of the two nodal values.
    assert_allclose(result.performance, [[1.0], [4.0]], rtol=1e-12, atol=1e-14)


def test_continuous_mapping_keeps_its_validated_nodes() -> None:
    """A continuous mapping rejects field assignment and ignores later edits of caller arrays."""
    nodes = np.array([0.0, 1.0])
    mapping = ContinuousVariableMapping(
        lambda rows: np.array([[row[0](0.5)] for row in rows]), (nodes,)
    )
    nodes[1] = 0.0
    with pytest.raises(FrozenInstanceError):
        mapping.parameter_points = (nodes,)  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        mapping.parameter_points[0][1] = 0.0
    assert_allclose(mapping.response(np.array([[0.0, 2.0]])).performance, [[1.0]], rtol=1e-12)


def test_copied_continuous_mapping_keeps_read_only_nodes() -> None:
    """A deep copy of a continuous mapping keeps read-only nodes, so its response cannot change."""
    original = ContinuousVariableMapping(
        lambda rows: np.array([[row[0](0.5)] for row in rows]), (np.array([0.0, 1.0]),)
    )
    restored = copy.deepcopy(original)
    with pytest.raises(ValueError, match="read-only"):
        restored.parameter_points[0][1] = 2.0
    assert_allclose(restored.response(np.array([[0.0, 2.0]])).performance, [[1.0]], rtol=1e-12)


def test_default_pchip_curves_equal_separate_constructions_bit_for_bit() -> None:
    """The default PCHIP curves equal one SciPy construction per design row, bit for bit."""
    # The queries include extrapolation on both sides.
    query = np.linspace(-0.5, 1.5, 33)

    def curve_values(designs: FunctionalDesignBatch) -> FloatArray:
        """Return every curve of every design at the query locations."""
        return np.array([np.concatenate([curve(query) for curve in design]) for design in designs])

    def separate_pchip(
        x: FloatArray, y: FloatArray, **options: object
    ) -> Callable[[object], object]:
        """Build one PCHIP curve, or a constant curve for one point, like the default."""
        if x.size == 1:
            return lambda location: np.full(np.shape(location), float(y[0]))
        return cast(Callable[[object], object], PchipInterpolator(x, y, **options))

    # Five free nodes with a fixed point inside, two free nodes with a fixed point
    # outside, and one free node.
    points = (np.linspace(0.0, 1.0, 5), np.array([0.0, 1.0]), np.array([0.5]))
    fixed = (
        (np.array([0.3]), np.array([2.0])),
        (np.array([1.2]), np.array([-1.0])),
        (np.empty(0), np.empty(0)),
    )
    samples = np.random.default_rng(5).normal(size=(12, 8))
    batch = ContinuousVariableMapping(curve_values, points, fixed).response(samples)
    reference = ContinuousVariableMapping(
        curve_values, points, fixed, interpolator_factory=separate_pchip
    ).response(samples)
    assert_array_equal(batch.performance, reference.performance)


def test_continuous_mapping_setup_expands_nodes_and_components() -> None:
    """Functional node counts expand bounds, starts, and components together."""

    def response(functional_sample: FunctionalDesignBatch) -> np.ndarray:
        """Evaluate the first function at 0.5 and the second at 10."""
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


def _explicit_node_setup(**settings: object) -> ContinuousMappingSetup:
    """Build the two-variable explicit-node setup; ``settings`` replace its arguments."""
    arguments: dict[str, object] = {
        "component_indices": ([0, 1],),
        "free_interpolation_nodes": ([0.0, 0.25, 1.0], [15.0]),
        "fixed_point_locations": [[0.25, np.nan]],
        "fixed_point_values": [[0.5, np.nan]],
    }
    arguments.update(settings)
    return ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](0.5), row[1](15.0)] for row in rows]),
        [[0.0, 10.0], [1.0, 20.0]],
        [[-1.0, 0.0], [1.0, 5.0]],
        [0.0, 2.0],
        **arguments,  # type: ignore[arg-type]
    )


def test_explicit_free_nodes_expand_bounds_initial_design_and_components() -> None:
    """Explicit free nodes expand bounds, initial design, and components like the grid."""
    setup = _explicit_node_setup()
    points = setup.mapping.parameter_points
    assert len(points) == 2
    # The fixed point at 0.25 replaces that node, so the free nodes are 0 and 1.
    assert_array_equal(points[0], [0.0, 1.0])
    assert_array_equal(points[1], [15.0])
    # The first variable has two free nodes, so its bounds and start appear twice.
    assert_array_equal(setup.functional_bounds, [[-1.0, -1.0, 0.0], [1.0, 1.0, 5.0]])
    assert_array_equal(setup.initial_design, [0.0, 0.0, 2.0])
    assert_array_equal(setup.component_indices[0], [0, 1, 2])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"free_interpolation_nodes": ([0.0, 1.0],)}, "one node vector per functional variable"),
        ({"free_interpolation_nodes": ([1.0, 0.0], [15.0])}, "strictly increasing finite"),
        ({"free_interpolation_nodes": ([0.0, 2.0], [15.0])}, "strictly increasing finite"),
        ({"free_interpolation_nodes": ([0.0, np.nan], [15.0])}, "strictly increasing finite"),
        ({"free_interpolation_nodes": ([], [15.0])}, "strictly increasing finite"),
        ({"free_interpolation_nodes": ([[0.0, 1.0]], [15.0])}, "strictly increasing finite"),
        # Count one equals the omitted default, so only other counts conflict.
        ({"number_of_free_interpolation_nodes": 2}, "cannot be combined"),
        ({"number_of_free_interpolation_nodes": [1, 2]}, "cannot be combined"),
    ],
)
def test_explicit_free_nodes_reject_invalid_or_conflicting_settings(
    settings: dict[str, object], message: str
) -> None:
    """Invalid explicit nodes, or explicit nodes with a grid count, raise before construction."""
    with pytest.raises(ValueError, match=message):
        _explicit_node_setup(**settings)


def test_fixed_functional_points_replace_free_nodes_and_transform_design_data() -> None:
    """Fixed functional points replace free nodes, and contradictory fixed values raise."""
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
    # The repeated fixed point at 0.5 replaces the middle of three free nodes.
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
    """An equal-endpoint location domain accepts one node and rejects two."""
    setup = ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](2.0)] for row in rows]),
        [[2.0], [2.0]],
        [[0.0], [1.0]],
        [0.4],
    )
    assert_allclose(setup.mapping.parameter_points[0], [2.0])
    # The one node sits at 2, so the function is the constant free value.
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
    """A fully fixed functional variable accepts a design with no free values."""
    setup = ContinuousVariableMapping.from_design_spaces(
        lambda rows: np.array([[row[0](0.7)] for row in rows]),
        [[0], [1]],
        [[0], [1]],
        [0.2],
        fixed_point_locations=[[0.5]],
        fixed_point_values=[[0.8]],
    )
    result = setup.mapping.response(np.empty((1, 0)))
    # The single fixed node defines the constant function 0.8.
    assert_allclose(result.performance, [[0.8]], atol=1e-14)
    assert setup.initial_design.size == 0


@pytest.mark.parametrize("scalar", [3.0, np.float64(3.0), np.array(3.0)])
def test_surrogate_mapping_accepts_equivalent_numeric_scalars(
    scalar: float | np.float64 | np.ndarray,
) -> None:
    """Python, NumPy, and zero-dimensional scalar predictions give one response row."""
    result = SurrogateMapping(performance_model=lambda _: scalar).response(np.array([[0]]))
    assert_allclose(result.performance, [[3]], atol=1e-14)


def test_surrogate_mapping_unwraps_prediction_data_field() -> None:
    """A surrogate mapping unwraps the mean field of a structured prediction."""

    @dataclass
    class Prediction:
        """Hold the predicted means in an attribute instead of returning an array."""

        mean: np.ndarray

    result = SurrogateMapping(performance_model=lambda _: Prediction(np.array([[4.0]]))).response(
        np.array([[0]])
    )
    assert_allclose(result.performance, [[4]], atol=1e-14)


@pytest.mark.parametrize("value", [-np.inf, np.inf, np.nan])
def test_surrogate_predictions_remain_finite(value: float) -> None:
    """Surrogate predictions reject infinity and NaN."""
    with pytest.raises(ValueError, match="finite"):
        SurrogateMapping(performance_model=lambda rows: [[value]]).response([[0.0]])


def test_design_outside_trusted_range_never_reaches_the_predictor_and_gets_inf() -> None:
    """Designs outside the trusted range skip prediction and get +inf."""
    queries: list[FloatArray] = []

    def model(rows: FloatArray) -> FloatArray:
        """Record each query and return twice its rows; raise for values above one."""
        queries.append(rows.copy())
        if np.any(rows > 1.0):
            raise ValueError("outside the training range")
        return 2.0 * rows

    # The model refuses x = 5, so a prediction of the outside row would raise.
    result = SurrogateMapping(
        performance_model=model, performance_trusted_range=np.array([[0.0], [1.0]])
    ).response(np.array([[0.5], [5.0]]))
    output = cast(SurrogateMappingMetadata, result.metadata)
    assert_array_equal(result.performance, [[1.0], [np.inf]])
    assert_array_equal(queries[0], [[0.5]])
    assert_array_equal(output.performance_prediction_skipped, [False, True])
    assert output.physical_feasibility_prediction_skipped is None
    # The empty box [inf; -inf] trusts no design, so the model gets a zero-row query.
    empty = SurrogateMapping(
        performance_model=model, performance_trusted_range=np.array([[np.inf], [-np.inf]])
    ).response(np.array([[0.5]]))
    assert queries[1].shape == (0, 1)
    assert_array_equal(empty.performance, [[np.inf]])
    assert cast(SurrogateMappingMetadata, empty.metadata).performance_prediction_metadata is None
    with pytest.raises(ValueError, match="without NaN"):
        SurrogateMapping(
            performance_model=model, performance_trusted_range=np.array([[np.nan], [1.0]])
        )


def _three_measure_model(rows: FloatArray) -> FloatArray:
    """Return the measures ``[x0, 2 * x0, 3 * x0 + x1]`` of each design row."""
    return np.column_stack((rows[:, 0], 2.0 * rows[:, 0], 3.0 * rows[:, 0] + rows[:, 1]))


def test_surrogate_mapping_selects_prediction_columns() -> None:
    """A measure index keeps the prediction columns that it names, in its order."""
    designs = np.array([[1.0, 0.0], [2.0, 1.0]])
    selected = SurrogateMapping(
        performance_model=_three_measure_model,
        performance_measure_index=np.array([2, 0, 0]),
        feasibility_model=_three_measure_model,
        feasibility_measure_index=[1],
    ).response(designs)
    # The model gives [1, 2, 3] and [2, 4, 7]; the index reorders and repeats them.
    assert_array_equal(selected.performance, [[3.0, 1.0, 1.0], [7.0, 2.0, 2.0]])
    assert_array_equal(selected.physical_feasibility, [[2.0], [4.0]])
    ranged = SurrogateMapping(
        performance_model=_three_measure_model,
        performance_measure_index=[2, 0, 0],
        performance_trusted_range=np.array([[0.0, -np.inf], [1.5, np.inf]]),
    ).response(designs)
    # The trusted range x0 <= 1.5 skips the second design.
    assert_array_equal(ranged.performance, [[3.0, 1.0, 1.0], [np.inf, np.inf, np.inf]])


def test_measure_index_outside_the_prediction_width_raises() -> None:
    """An index at or above the prediction width raises, also for a zero-row query."""
    # The width is known only after the model answers, so the response raises.
    for trusted_range in (None, np.array([[np.inf, np.inf], [-np.inf, -np.inf]])):
        mapping = SurrogateMapping(
            performance_model=_three_measure_model,
            performance_measure_index=[3],
            performance_trusted_range=trusted_range,
        )
        with pytest.raises(ValueError, match="selects a column outside the prediction width"):
            mapping.response(np.array([[1.0, 0.0]]))


@pytest.mark.parametrize("index", [[], [-1], [1.0], [True], [[0]]])
def test_measure_index_must_be_a_nonempty_vector_of_nonnegative_integers(
    index: list[object],
) -> None:
    """Construction rejects an index that is not a nonempty vector of nonnegative integers."""
    with pytest.raises(ValueError, match="nonempty vector of nonnegative integers"):
        SurrogateMapping(performance_model=_three_measure_model, performance_measure_index=index)  # type: ignore[arg-type]


def test_unsigned_measure_index_above_the_int64_range_raises() -> None:
    """Construction rejects a ``uint64`` index entry that ``int64`` cannot hold."""
    # An int64 cast wraps 2**64 - 1 to -1, which would select the last column.
    with pytest.raises(ValueError, match="above the largest int64 value"):
        SurrogateMapping(
            performance_model=_three_measure_model,
            performance_measure_index=np.array([0, 2**64 - 1], dtype=np.uint64),
        )
    # The largest int64 value converts exactly and reaches the response width check.
    largest = SurrogateMapping(
        performance_model=_three_measure_model,
        performance_measure_index=np.array([np.iinfo(np.int64).max], dtype=np.uint64),
    )
    with pytest.raises(ValueError, match="selects a column outside the prediction width"):
        largest.response(np.array([[1.0, 0.0]]))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"performance_trusted_range": [[0.0], [1.0]], "default_performance": [1.0]},
            "performance_trusted_range requires a performance model",
        ),
        (
            {"feasibility_trusted_range": [[0.0], [1.0]], "default_feasibility": [5.0, 6.0]},
            "feasibility_trusted_range requires a feasibility model",
        ),
        (
            {"performance_measure_index": [0], "default_performance": [1.0]},
            "performance_measure_index requires a performance model",
        ),
        (
            {"feasibility_measure_index": [1], "default_feasibility": [5.0, 6.0]},
            "feasibility_measure_index requires a feasibility model",
        ),
    ],
)
def test_trusted_range_or_measure_index_without_its_model_raises(
    settings: dict[str, list[float] | list[list[float]] | list[int]], message: str
) -> None:
    """A trusted range or a measure index without the model of its group raises."""
    with pytest.raises(ValueError, match=message):
        SurrogateMapping(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_mapping_group_has_no_columns(n_sample: int) -> None:
    """An empty mapping group has zero columns and the requested row count."""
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
    value: float | list[float], n_sample: int, expected: list[list[float]]
) -> None:
    """Vector output orientation follows the number of requested designs."""
    result = coerce_mapping_result(value, n_sample)
    assert_allclose(result.performance, expected, atol=1e-12)


@pytest.mark.parametrize("value", [[1.0, 2.0, 3.0], 4.0], ids=["vector", "scalar"])
def test_group_without_one_row_per_design_is_rejected(value: float | list[float]) -> None:
    """A scalar or vector group without one row per design is rejected."""
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2)


def test_one_entry_mapping_tuple_is_the_performance_group() -> None:
    """A one-entry mapping tuple is a performance-only result."""
    result = coerce_mapping_result(([[1.0], [2.0]],), 2)
    assert_allclose(result.performance, [[1.0], [2.0]], atol=1e-12)
    assert result.physical_feasibility is None


def test_mapping_result_rejects_a_deficit_record() -> None:
    """Mapping-result coercion rejects a deficit record."""
    # Deficits are normalized violations, not raw measures.
    deficits = DesignEvaluation(np.zeros((1, 1)), np.zeros((1, 0)))
    with pytest.raises(TypeError, match="MappingResult"):
        coerce_mapping_result(deficits, 1)


@pytest.mark.parametrize(
    "value",
    [MappingResult([[1.0], [np.inf]]), ([[1.0], [np.inf]], None)],
    ids=["record", "tuple"],
)
def test_finite_mapping_result_rejects_infinity(
    value: MappingResult | tuple[list[list[float]], None],
) -> None:
    """Finite-only coercion rejects infinite measures in record and tuple forms."""
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2, finite=True)


def test_default_mapping_result_keeps_signed_infinity() -> None:
    """Default mapping-result coercion keeps the sign of infinity."""
    result = coerce_mapping_result(([[-np.inf], [np.inf]], None), 2)
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])


def test_sample_evaluation_normalizes_vectorized_and_scalar_callables() -> None:
    """Vectorized and per-row sample evaluation give the same aligned results."""
    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    vectorized = evaluate_samples(lambda value: np.sum(value, axis=1), samples)
    scalar = evaluate_samples(lambda value: np.sum(value), samples, vectorized=False)
    assert_allclose(vectorized, [[3.0], [7.0]])
    assert_allclose(scalar, vectorized)


def test_per_row_evaluation_with_executor_keeps_row_order() -> None:
    """Per-row evaluation through an executor keeps row order and rejects a non-executor."""
    samples = np.array([[float(index), float(index)] for index in range(20)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = evaluate_samples(
            lambda row: [row[0], np.sum(row)], samples, vectorized=False, executor=pool
        )
    assert_array_equal(
        result, evaluate_samples(lambda row: [row[0], np.sum(row)], samples, vectorized=False)
    )
    # Row i holds (i, 2 i), so a result in the wrong row changes the first column.
    assert_array_equal(result[:, 0], np.arange(20.0))
    with pytest.raises(TypeError, match="executor"):
        evaluate_samples(
            np.sum, samples, vectorized=False, executor=cast(ThreadPoolExecutor, object())
        )


@pytest.mark.parametrize("vectorized", [True, False])
def test_sample_callbacks_reject_complex_values_before_cast(vectorized: bool) -> None:
    """Vectorized and per-row callbacks reject complex outputs before conversion."""
    with pytest.raises(ValueError, match="function output"):
        evaluate_samples(lambda _: np.array([[1 + 2j]]), [[0]], vectorized=vectorized)


def test_empty_per_row_evaluation_requires_schema_and_never_calls_function() -> None:
    """Empty per-row evaluation needs an output shape and never calls the function."""

    def unexpected_call(point: FloatArray) -> Never:
        """Fail if an empty per-row evaluation calls the user function."""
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
