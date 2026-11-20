# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check design mappings, mapping-result coercion, and sample-wise function evaluation.

A mapping converts design rows into performance and physical feasibility measures. Each test
controls the supplied function and checks the returned row-aligned outputs.
"""

from __future__ import annotations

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
    """Check callable multiple result contract.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Row sums are 3 and 7; row products are 2 and 12. The third tuple field is borrowed output data.

    Regression: Tuple mappings must retain both measure groups and metadata.
    """
    mapping = CallableMapping(
        lambda sample: (np.sum(sample, axis=1), np.prod(sample, axis=1), {"ok": True}),
        parameter_mode="omit",
    )
    result = mapping.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(result.performance, [[3.0], [7.0]])
    assert_allclose(result.physical_feasibility, [[2.0], [12.0]])
    assert result.metadata == {"ok": True}


def test_callable_mapping_preserves_signed_signals_and_absent_group() -> None:
    """Check callable mapping preserves signed signals and absent group.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Signed infinity is a result signal in nonfinite-permitting mappings. None denotes an absent
    group and absent metadata.

    Regression: Callable mappings must preserve signed infinity and an absent feasibility group.
    """
    result = CallableMapping(
        lambda rows: (np.where(rows == 0.0, -np.inf, np.where(rows == 1.0, np.inf, 2.0)), None)
    ).response([[0.0], [1.0], [2.0]])
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])
    assert_allclose(result.performance[2], [2.0], atol=1e-12)
    assert result.physical_feasibility is None
    assert result.metadata is None


def test_mapping_tuple_none_preserves_an_absent_performance_output() -> None:
    """Check mapping tuple none preserves an absent performance output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    None differs from a numeric output; the second tuple entry supplies two unit feasibility
    responses.

    Regression: An absent performance output must not erase the available feasibility rows.
    """
    mapping = CallableMapping(lambda points: (None, np.ones((len(points), 1))))
    result = mapping.response(np.zeros((2, 1)))
    assert result.performance is None
    assert_allclose(result.physical_feasibility, [[1.0], [1.0]], atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_mapping_tuple_preserves_known_empty_output_axes(shape: tuple[int, int]) -> None:
    """Check mapping tuple preserves known empty output axes.

    Parameters
    ----------
    shape : tuple[int, int]
        Declared empty-output shape: (0, 2) or (3, 0).

    Returns
    -------
    None
        No value.

    Notes
    -----
    Shapes (0, 2) and (3, 0) carry different schema information and must remain unchanged.

    Regression: Known empty mapping outputs must keep their declared row and column axes.
    """
    samples = np.zeros((shape[0], 1))
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty(shape)))
    result = mapping.response(samples)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == shape


def test_mapping_rejects_wrong_rows_even_when_supplied_output_has_no_columns() -> None:
    """Check mapping rejects wrong rows even when supplied output has no columns.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A (2, 0) output cannot align with three requested designs, despite having no values.

    Regression: Zero-column outputs must still validate their row count.
    """
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty((2, 0))))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((3, 1)))


def test_default_feasibility_repeats_for_every_design_row() -> None:
    """Check default feasibility repeats for every design row.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The vector [-2, -3] supplies two feasibility measures, not two design rows.

    Regression: Default feasibility vectors must repeat for every requested design.
    """
    mapping = CallableMapping(lambda designs: designs, default_feasibility=[-2.0, -3.0])
    result = mapping.response(np.array([[1.0], [2.0]]))
    assert_allclose(result.physical_feasibility, [[-2.0, -3.0], [-2.0, -3.0]])


def test_separate_feasibility_function_receives_its_parameters_and_keeps_outputs() -> None:
    """Check separate feasibility function receives its parameters and keeps outputs.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Multiplication by two gives performance [2, 4]; addition of three gives feasibility [4, 5]. The
    two callback payloads remain distinct.

    Regression: Separate feasibility callbacks must keep their parameters and metadata.
    """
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
    """Check system feasibility output takes precedence over feasibility function.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The system supplies -designs, so the fallback value 99 must not replace it.

    Regression: System feasibility must override the separate fallback callback.
    """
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
    """Check callable configuration fails at construction.

    Parameters
    ----------
    options : dict[str, object]
        Parameterized option mapping or control value for the stated validation case.
    error : type[Exception]
        Expected exception class for this invalid input case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Cases use absent or noncallable functions, an unsupported mode string, or a nonstring mode. Each
    names its invalid option.

    Regression: Invalid callback and parameter-mode controls must fail during construction.
    """
    arguments: dict[str, object] = {"system_function": lambda sample: sample} | options
    with pytest.raises(error, match=token):
        CallableMapping(**arguments)  # type: ignore[arg-type]


def test_callback_error_propagates_unchanged() -> None:
    """Check callback error propagates unchanged.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Rewrapping the controlled RuntimeError would lose caller-owned failure identity.

    Regression: User callback failures must propagate as the same exception object.
    """
    failure = RuntimeError("controlled mapping failure")

    def failed(_: np.ndarray) -> Never:
        """Raise the exact captured callback exception.

        Parameters
        ----------
        _ : numpy.ndarray
            Design matrix supplied by the mapping; deliberately unused.

        Returns
        -------
        Never
            No value; always raises the captured RuntimeError object.

        Notes
        -----
        Exception identity exposes wrappers that replace the caller's failure.
        """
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
    """Check mapping rejects complex results and defaults before conversion.

    Parameters
    ----------
    invalid : numpy.ndarray
        Controlled invalid raw data passed to the validator named by the test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Complex arrays remain invalid even when stored as object entries or when the imaginary part is
    zero.

    Regression: Complex results and defaults must fail before real conversion.
    """
    with pytest.raises(ValueError, match="performance"):
        CallableMapping(lambda points: invalid).response([[0.0]])
    with pytest.raises(ValueError, match="default_feasibility"):
        CallableMapping(lambda points: [[1.0]], default_feasibility=invalid).response([[0.0]])


def test_fixed_mapping_reconstructs_columns() -> None:
    """Check fixed mapping reconstructs columns.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Inserting 10 and 20 at columns one and three leaves the supplied free columns at positions zero
    and two.

    Regression: Fixed-variable mappings must reconstruct the original column order.
    """
    mapping = CallableMapping(lambda sample: sample, parameter_mode="omit")
    fixed = FixedVariableMapping(mapping, 4, [1, 3], [10.0, 20.0])
    result = fixed.response(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert_allclose(result.performance, [[1.0, 10.0, 2.0, 20.0], [3.0, 10.0, 4.0, 20.0]])


def test_fixed_mapping_keeps_its_validated_columns_after_input_changes() -> None:
    """Check that a fixed-variable mapping cannot change after its construction checks.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The caller later writes into its own index and value arrays. The mapping holds copies, so
    the free columns stay ``[0, 2]`` and the fixed values stay 10 and 20. Field reassignment
    raises, so the computed free indices cannot become stale.

    Regression: The free indices and fixed values must stay those checked at construction.
    """
    indices = np.array([1, 3])
    values = np.array([10.0, 20.0])
    fixed = FixedVariableMapping(
        CallableMapping(lambda sample: sample, parameter_mode="omit"), 4, indices, values
    )
    indices[0] = 0
    values[0] = -1.0
    assert_array_equal(fixed.free_indices, [0, 2])
    assert_allclose(fixed.expand(np.array([[1.0, 2.0]])), [[1.0, 10.0, 2.0, 20.0]])
    with pytest.raises(FrozenInstanceError):
        fixed.n_dimension = 3  # type: ignore[misc]


def test_restored_fixed_mapping_keeps_read_only_vectors_and_its_columns() -> None:
    """Check that a pickled fixed-variable mapping restores read-only vectors and its free columns.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Pickle restores NumPy arrays as writable arrays. The restored mapping must still refuse a
    write into its index and value vectors, so that the free columns ``[0, 2]`` and the fixed
    value 10 hold. The restored mapping then expands a free row exactly as the original does.

    Regression: Before, a restored mapping had writable vectors. A write into its fixed indices
    left the free indices stale, and ``expand`` returned an unwritten column.
    """
    original = FixedVariableMapping(CallableMapping(np.sum, parameter_mode="omit"), 3, [1], [10.0])
    restored = pickle.loads(pickle.dumps(original))
    with pytest.raises(ValueError, match="read-only"):
        cast(np.ndarray, restored.fixed_indices)[0] = 0
    with pytest.raises(ValueError, match="read-only"):
        cast(np.ndarray, restored.fixed_values)[0] = -1.0
    assert_array_equal(restored.free_indices, [0, 2])
    assert_array_equal(restored.expand([[1.0, 2.0]]), [[1.0, 10.0, 2.0]])


def test_fixed_mapping_validates_underlying_response_rows() -> None:
    """Check fixed mapping validates underlying response rows.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The controlled collaborator supplies one row for two free-variable designs.

    Regression: Fixed-variable wrappers must not accept an underlying result with too few rows.
    """

    class WrongRows:
        """Return an undersized response to exercise fixed-variable wrapper row checks."""

        def response(self, points: FloatArray, /) -> MappingResult:
            """Return one performance row regardless of the requested design count.

            Parameters
            ----------
            points : FloatArray
                Reconstructed finite full-design matrix; deliberately ignored.

            Returns
            -------
            MappingResult
                MappingResult with the single performance entry four.

            Notes
            -----
            The fixed-variable wrapper must reject this row mismatch for a two-row request.
            """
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
    """Check fixed mapping rejects lossy integer coercions.

    Parameters
    ----------
    dimension : int | float | bool
        Parameterized declared dimension or workbook metadata, including invalid cases.
    indices : list[int | float | bool | complex]
        Raw index values that must fail the stated integer-domain check.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Fractional, Boolean, infinite, and complex indices are invalid. Dimensions must be positive
    non-Boolean integers.

    Regression: Fixed mapping setup must reject lossy index and dimension coercions.
    """
    with pytest.raises(ValueError, match=token):
        FixedVariableMapping(CallableMapping(lambda sample: sample), dimension, indices, [1.0])  # type: ignore[arg-type]


def test_fixed_mapping_transforms_all_related_design_data() -> None:
    """Check fixed mapping transforms all related design data.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Free columns zero and two become positions zero and one. A component containing only fixed
    columns becomes empty.

    Regression: Fixed-column removal must transform all related design data.
    """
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
        """Evaluate the first functional variable at its midpoint in every design.

        Parameters
        ----------
        designs : FunctionalDesignBatch
            Batch of designs whose first entry is a real interpolation callable on [0, 1].

        Returns
        -------
        MappingResult
            MappingResult with one performance column containing the evaluations at 0.5.

        Notes
        -----
        Linear interpolation at the midpoint averages the two endpoint values independently for each
        design.
        """
        return MappingResult(np.array([[float(design[0](0.5))] for design in designs]))


@pytest.mark.parametrize(
    "consumer",
    [lambda rows: np.array([[row[0](0.5)] for row in rows]), _MidpointConsumer()],
    ids=["callable", "response-object"],
)
def test_continuous_mapping_interpolates_each_design_row_independently(
    consumer: Callable[[FunctionalDesignBatch], np.ndarray] | _MidpointConsumer,
) -> None:
    """Check continuous mapping interpolates each design row independently.

    Parameters
    ----------
    consumer : Callable[[FunctionalDesignBatch], numpy.ndarray] | _MidpointConsumer
        Functional-design callback or response object that evaluates the first function at 0.5.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Linear interpolation between nodes at 0 and 1 gives the mean of the two nodal values.

    Regression: Functional interpolation must not share nodal values between design rows.
    """
    mapping = ContinuousVariableMapping(consumer, (np.array([0.0, 1.0]),))
    result = mapping.response(np.array([[0.0, 2.0], [2.0, 6.0]]))
    assert_allclose(result.performance, [[1.0], [4.0]], rtol=1e-12, atol=1e-14)


def test_default_pchip_curves_equal_separate_constructions_bit_for_bit() -> None:
    """Check that the default PCHIP curves equal one SciPy construction per design row.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The reference factory builds one ``PchipInterpolator`` per row and variable. The variables
    have five free nodes with a fixed point inside, two free nodes with a fixed point outside,
    and one free node. The queries include extrapolation on both sides.

    Regression: The default interpolator must give the same curve values as separate per-row
    PCHIP constructions.
    """
    query = np.linspace(-0.5, 1.5, 33)

    def curve_values(designs: FunctionalDesignBatch) -> FloatArray:
        """Return every curve of every design at the query locations.

        Parameters
        ----------
        designs : FunctionalDesignBatch
            Designs with one interpolation callable per functional variable.

        Returns
        -------
        FloatArray
            One row per design with the concatenated curve values at ``query``.
        """
        return np.array([np.concatenate([curve(query) for curve in design]) for design in designs])

    def separate_pchip(
        x: FloatArray, y: FloatArray, **options: object
    ) -> Callable[[object], object]:
        """Build one PCHIP curve or one constant curve, as the default factory does.

        Parameters
        ----------
        x, y : FloatArray
            Strictly increasing support locations and their values.
        **options : object
            PCHIP keyword options.

        Returns
        -------
        Callable[[object], object]
            PCHIP curve for two or more points, or a constant curve for one point.
        """
        if x.size == 1:
            return lambda location: np.full(np.shape(location), float(y[0]))
        return cast(Callable[[object], object], PchipInterpolator(x, y, **options))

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
    """Check continuous mapping setup expands nodes and components.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The two-node first function has midpoint one. The one-node second function is constant three, so
    its evaluation at ten stays three.

    Regression: Functional node counts must expand bounds, starts, and components together.
    """

    def response(functional_sample: FunctionalDesignBatch) -> np.ndarray:
        """Evaluate the two functional variables at their specified query locations.

        Parameters
        ----------
        functional_sample : FunctionalDesignBatch
            Functional-design batch with two interpolation callables per design.

        Returns
        -------
        numpy.ndarray
            Matrix with first-function values at 0.5 and second-function values at 10.

        Notes
        -----
        The first function is linear between two nodes; the second has one node and is constant.
        """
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
    """Build the two-variable functional setup of the explicit-node tests.

    Parameters
    ----------
    **settings : object
        Keyword arguments of :meth:`ContinuousVariableMapping.from_design_spaces` that replace
        the defaults of this fixture.

    Returns
    -------
    ContinuousMappingSetup
        Setup with base bounds ``[0, 1]`` and ``[10, 20]``, value bounds ``[-1, 1]`` and ``[0, 5]``,
        the initial values ``[0, 2]``, and one component of both variables.
    """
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
    """Explicit node coordinates replace the grid and expand the design data like the grid.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The first variable has the nodes ``0, 0.25, 1`` and a fixed point at ``0.25``, so two free
    nodes remain, ``0`` and ``1``. The second variable has the one node ``15``. Its value bounds and
    initial value appear once, those of the first variable twice: bounds
    ``[[-1, -1, 0], [1, 1, 5]]``, initial design ``[0, 0, 2]``, and the component ``[0, 1]`` covers
    the values ``[0, 1, 2]``.

    Regression: Explicit nodes need a manual expansion of bounds, starts, and components.
    """
    setup = _explicit_node_setup()
    points = setup.mapping.parameter_points
    assert len(points) == 2
    assert_array_equal(points[0], [0.0, 1.0])
    assert_array_equal(points[1], [15.0])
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
        ({"number_of_free_interpolation_nodes": 2}, "cannot be combined"),
        ({"number_of_free_interpolation_nodes": [1, 2]}, "cannot be combined"),
    ],
)
def test_explicit_free_nodes_reject_invalid_or_conflicting_settings(
    settings: dict[str, object], message: str
) -> None:
    """Invalid explicit nodes, or explicit nodes with a grid count, raise before construction.

    Parameters
    ----------
    settings : dict[str, object]
        One invalid or conflicting setting of the explicit-node fixture.
    message : str
        Expected part of the error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each functional variable needs one nonempty, strictly increasing, finite node vector inside
    its base bounds. A node count other than one requests a grid, which explicit nodes replace.
    The default count one cannot be told apart from an omitted count, so it is accepted.

    Regression: Invalid nodes pass, or a grid count is silently ignored.
    """
    with pytest.raises(ValueError, match=message):
        _explicit_node_setup(**settings)


def test_fixed_functional_points_replace_free_nodes_and_transform_design_data() -> None:
    """Check fixed functional points replace free nodes and transform design data.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A repeated fixed location at 0.5 with value 0.8 leaves two free nodes; disagreeing fixed values
    cannot define a function.

    Regression: Fixed nodes must replace free nodes and reject contradictory values.
    """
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
    """Check equal endpoint location domain accepts one node and rejects two.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The one-node midpoint of the domain [2, 2] is 2, so the function is constant there.

    Regression: Equal-endpoint domains must reject multiple free nodes.
    """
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
    """Check fully fixed functional variable accepts zero free values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Its single fixed node defines the constant function 0.8, so evaluation at 0.7 needs no free
    parameter.

    Regression: A fully fixed functional variable must accept a design with no free values.
    """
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
def test_surrogate_mapping_accepts_equivalent_numeric_scalars(
    scalar: float | np.float64 | np.ndarray,
) -> None:
    """Check surrogate mapping accepts equivalent numeric scalars.

    Parameters
    ----------
    scalar : float | numpy.float64 | numpy.ndarray
        Equivalent Python, NumPy-scalar, or zero-dimensional prediction value three.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A Python float, NumPy scalar, and zero-dimensional array all encode the single prediction three.

    Regression: Equivalent scalar prediction forms must normalize to one numeric response row.
    """
    result = SurrogateMapping(performance_model=lambda _: scalar).response(np.array([[0]]))
    assert_allclose(result.performance, [[3]], atol=1e-14)


def test_surrogate_mapping_unwraps_prediction_data_field() -> None:
    """Check surrogate mapping unwraps prediction data field.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The prediction record stores its numeric value in mean, which must become the performance array
    [[4]].

    Regression: Surrogate results must unwrap a structured prediction's mean field.
    """

    @dataclass
    class Prediction:
        """Expose predicted means through an attribute rather than an array return.

        Parameters
        ----------
        mean : numpy.ndarray
            Finite response matrix whose rows must match the requested design batch.
        """

        mean: np.ndarray

    result = SurrogateMapping(performance_model=lambda _: Prediction(np.array([[4.0]]))).response(
        np.array([[0]])
    )
    assert_allclose(result.performance, [[4]], atol=1e-14)


@pytest.mark.parametrize("value", [-np.inf, np.inf, np.nan])
def test_surrogate_predictions_remain_finite(value: float) -> None:
    """Check surrogate predictions remain finite.

    Parameters
    ----------
    value : float
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A surrogate prediction has a finite numeric contract, unlike explicit result signals in ordinary
    mappings.

    Regression: Surrogate predictions must reject infinity and NaN.
    """
    with pytest.raises(ValueError, match="finite"):
        SurrogateMapping(performance_model=lambda rows: [[value]]).response([[0.0]])


def test_design_outside_trusted_range_never_reaches_the_predictor_and_gets_inf() -> None:
    """Check design outside trusted range never reaches the predictor and gets inf.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The box [0, 1] admits x = 0.5 only. The model predicts 2x and refuses x = 5.

    The design x = 5 is skipped before prediction, so it gets +inf and the refusal never happens.
    The empty box [inf; -inf] sends a zero-row query, which declares one column.

    Regression: Untrusted rows must skip prediction and receive rejection values.
    """
    queries: list[FloatArray] = []

    def model(rows: FloatArray) -> FloatArray:
        """Record trusted queries and double their design coordinates.

        Parameters
        ----------
        rows : FloatArray
            Real query matrix; valid values are at most one, and empty batches are supported.

        Returns
        -------
        FloatArray
            Matrix equal to twice rows, including its zero-row schema.

        Notes
        -----
        Any coordinate above one raises ValueError, making unwanted untrusted prediction observable.
        """
        queries.append(rows.copy())
        if np.any(rows > 1.0):
            raise ValueError("outside the training range")
        return 2.0 * rows

    result = SurrogateMapping(
        performance_model=model, performance_trusted_range=np.array([[0.0], [1.0]])
    ).response(np.array([[0.5], [5.0]]))
    output = cast(SurrogateMappingMetadata, result.metadata)
    assert_array_equal(result.performance, [[1.0], [np.inf]])
    assert_array_equal(queries[0], [[0.5]])
    assert_array_equal(output.performance_prediction_skipped, [False, True])
    assert output.physical_feasibility_prediction_skipped is None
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
    """Return the measures ``[x0, 2 * x0, 3 * x0 + x1]`` of each design row.

    Parameters
    ----------
    rows : FloatArray
        Design rows with two coordinates; a zero-row query is allowed.

    Returns
    -------
    FloatArray
        Three measure columns per row.
    """
    return np.column_stack((rows[:, 0], 2.0 * rows[:, 0], 3.0 * rows[:, 0] + rows[:, 1]))


def test_surrogate_mapping_selects_prediction_columns() -> None:
    """A measure index keeps the prediction columns that it names, in its order.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The model gives ``[1, 2, 3]`` for the design ``[1, 0]`` and ``[2, 4, 7]`` for ``[2, 1]``. The
    index ``[2, 0, 0]`` gives ``[3, 1, 1]`` and ``[7, 2, 2]``: the last column first, then the first
    column twice. With the trusted range ``x0 <= 1.5``, the second design is skipped, so every
    selected column holds ``+inf``. The feasibility index ``[1]`` keeps the second column only.

    Regression: The index is ignored, or the selected columns leave the index order.
    """
    designs = np.array([[1.0, 0.0], [2.0, 1.0]])
    selected = SurrogateMapping(
        performance_model=_three_measure_model,
        performance_measure_index=np.array([2, 0, 0]),
        feasibility_model=_three_measure_model,
        feasibility_measure_index=[1],
    ).response(designs)
    assert_array_equal(selected.performance, [[3.0, 1.0, 1.0], [7.0, 2.0, 2.0]])
    assert_array_equal(selected.physical_feasibility, [[2.0], [4.0]])
    ranged = SurrogateMapping(
        performance_model=_three_measure_model,
        performance_measure_index=[2, 0, 0],
        performance_trusted_range=np.array([[0.0, -np.inf], [1.5, np.inf]]),
    ).response(designs)
    assert_array_equal(ranged.performance, [[3.0, 1.0, 1.0], [np.inf, np.inf, np.inf]])


def test_measure_index_outside_the_prediction_width_raises() -> None:
    """An index at or above the prediction width raises after the prediction is validated.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The prediction has three columns, so index 3 names no column. The width is known only when
    the model answers, so the response raises, also for a zero-row query of an empty range.

    Regression: An index outside the prediction wraps around or is silently dropped.
    """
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
    """Construction rejects an index that is not a nonempty vector of nonnegative integers.

    Parameters
    ----------
    index : list[object]
        Invalid measure index: empty, negative, real, Boolean, or two-dimensional.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``None`` already keeps every column, so an empty index has no second meaning. A real value
    or a Boolean is not a column number.

    Regression: An invalid index is accepted and selects the wrong columns.
    """
    with pytest.raises(ValueError, match="nonempty vector of nonnegative integers"):
        SurrogateMapping(performance_model=_three_measure_model, performance_measure_index=index)  # type: ignore[arg-type]


def test_unsigned_measure_index_above_the_int64_range_raises() -> None:
    """Construction rejects a ``uint64`` index entry that ``int64`` cannot hold.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The ``int64`` conversion wraps ``2**64 - 1`` to ``-1``, which selects the last prediction
    column. The largest ``int64`` value still converts exactly, so it reaches the width check of
    the response.

    Regression: A large unsigned index wraps to a negative value and silently selects a column
    from the end of the prediction.
    """
    with pytest.raises(ValueError, match="above the largest int64 value"):
        SurrogateMapping(
            performance_model=_three_measure_model,
            performance_measure_index=np.array([0, 2**64 - 1], dtype=np.uint64),
        )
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
    """A trusted range or a measure index without the model of its group is an input error.

    Parameters
    ----------
    settings : dict
        One range or index and the default row of the same group, without its model.
    message : str
        Expected error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A range restricts which designs reach a model, and an index selects prediction columns. A
    default row describes the selected response already and has no prediction, so either input
    would change nothing.

    Regression: A range or an index without its model is silently accepted.
    """
    with pytest.raises(ValueError, match=message):
        SurrogateMapping(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_sample", [0, 1, 3])
def test_empty_mapping_group_has_no_columns(n_sample: int) -> None:
    """Check empty mapping group has no columns.

    Parameters
    ----------
    n_sample : int
        Requested sample-row count: zero, one, or three.

    Returns
    -------
    None
        No value.

    Notes
    -----
    An empty list denotes zero columns. The separate performance output still has one column for
    every requested design.

    Regression: Empty mapping groups must preserve the requested row count.
    """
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
    """Check vector orientation follows the request size.

    Parameters
    ----------
    value : float | list[float]
        Raw input value supplied by the stated valid or invalid parameterized case.
    n_sample : int
        Requested sample-row count: zero, one, or three.
    expected : list[list[float]]
        Literal expected values calculated independently for this parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Three values are a column for three designs and one row for one design. A scalar is valid for
    one design only.

    Regression: Vector output orientation must follow the number of requested designs.
    """
    result = coerce_mapping_result(value, n_sample)
    assert_allclose(result.performance, expected, atol=1e-12)


@pytest.mark.parametrize("value", [[1.0, 2.0, 3.0], 4.0], ids=["vector", "scalar"])
def test_group_without_one_row_per_design_is_rejected(value: float | list[float]) -> None:
    """Check group without one row per design is rejected.

    Parameters
    ----------
    value : float | list[float]
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Neither a scalar nor three values supplies exactly two response rows.

    Regression: Scalar and vector groups must not broadcast to an incompatible design count.
    """
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2)


def test_one_entry_mapping_tuple_is_the_performance_group() -> None:
    """Check one entry mapping tuple is the performance group.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The sole tuple entry provides two performance rows; feasibility stays absent.

    Regression: A one-entry mapping tuple must remain a performance-only result.
    """
    result = coerce_mapping_result(([[1.0], [2.0]],), 2)
    assert_allclose(result.performance, [[1.0], [2.0]], atol=1e-12)
    assert result.physical_feasibility is None


def test_mapping_result_rejects_a_deficit_record() -> None:
    """Check mapping result rejects a deficit record.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Deficits encode normalized violations, which differ from the raw measure domain.

    Regression: Measure coercion must not reinterpret a deficit record as a mapping result.
    """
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
    """Check finite mapping result rejects infinity.

    Parameters
    ----------
    value : MappingResult | tuple[list[list[float]], None]
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The finite keyword tightens the default signal-permitting contract for the performance output.

    Regression: Finite-only coercion must reject infinite measures in both record and tuple forms.
    """
    with pytest.raises(ValueError, match="performance"):
        coerce_mapping_result(value, 2, finite=True)


def test_default_mapping_result_keeps_signed_infinity() -> None:
    """Check default mapping result keeps signed infinity.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Negative and positive infinity carry distinct result signals, so neither may become missing data
    or the opposite sign.

    Regression: Default measure coercion must preserve the sign of infinity.
    """
    result = coerce_mapping_result(([[-np.inf], [np.inf]], None), 2)
    assert np.isneginf(result.performance[0, 0])
    assert np.isposinf(result.performance[1, 0])


def test_sample_evaluation_normalizes_vectorized_and_scalar_callables() -> None:
    """Check sample evaluation normalizes vectorized and scalar callables.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The sample row sums are three and seven in either callback mode.

    Regression: Vectorized and per-row evaluation must keep aligned results.
    """
    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    vectorized = evaluate_samples(lambda value: np.sum(value, axis=1), samples)
    scalar = evaluate_samples(lambda value: np.sum(value), samples, vectorized=False)
    assert_allclose(vectorized, [[3.0], [7.0]])
    assert_allclose(scalar, vectorized)


def test_per_row_evaluation_with_executor_keeps_row_order() -> None:
    """Check that per-row evaluation through a thread pool keeps each result in its row.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each call returns its row index and the row sum. Row ``i`` holds ``(i, 2 i)``, so a
    result in the wrong row changes the first column. A plain object is not an executor.

    Regression: Executor results must stay paired with their input rows.
    """
    samples = np.array([[float(index), float(index)] for index in range(20)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = evaluate_samples(
            lambda row: [row[0], np.sum(row)], samples, vectorized=False, executor=pool
        )
    assert_array_equal(
        result, evaluate_samples(lambda row: [row[0], np.sum(row)], samples, vectorized=False)
    )
    assert_array_equal(result[:, 0], np.arange(20.0))
    with pytest.raises(TypeError, match="executor"):
        evaluate_samples(
            np.sum, samples, vectorized=False, executor=cast(ThreadPoolExecutor, object())
        )


@pytest.mark.parametrize("vectorized", [True, False])
def test_sample_callbacks_reject_complex_values_before_cast(vectorized: bool) -> None:
    """Check sample callbacks reject complex values before cast.

    Parameters
    ----------
    vectorized : bool
        Whether the callback processes the full sample matrix or one design at a time.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both vectorized and per-row evaluation require real callback results.

    Regression: Function adapters must reject complex outputs before floating-point conversion.
    """
    with pytest.raises(ValueError, match="function output"):
        evaluate_samples(lambda _: np.array([[1 + 2j]]), [[0]], vectorized=vectorized)


def test_empty_per_row_evaluation_requires_schema_and_never_calls_function() -> None:
    """Check empty per row evaluation requires schema and never calls function.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    There is no sample from which to infer output shape. Explicit (3, 2) and scalar schemas give (0,
    3, 2) and (0, 1); negative sizes are invalid.

    Regression: Empty per-row evaluation must use explicit schema without a callback.
    """

    def unexpected_call(point: FloatArray) -> Never:
        """Fail if an empty per-row evaluation invokes the user function.

        Parameters
        ----------
        point : FloatArray
            Unexpected individual design vector; deliberately unused.

        Returns
        -------
        Never
            No value; always raises AssertionError with an empty-batch marker.

        Notes
        -----
        No sample exists in an empty batch, so only explicit output schema can define its result.
        """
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
