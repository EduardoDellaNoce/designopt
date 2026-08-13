"""Composable bottom-up mappings for design evaluations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np
from scipy.interpolate import PchipInterpolator

from designopt.core._arrays import FloatArray, IntArray, as_samples, as_vector

type MappingMetadata = object
type SystemFunction = Callable[..., object]
type Interpolator = Callable[[object], object]
type InterpolatorFactory = Callable[..., Interpolator]


def _default_interpolator_factory(
    x: FloatArray,
    y: FloatArray,
    **options: object,
) -> Interpolator:
    """Create a constant or shape-preserving interpolator for one variable."""

    if x.size == 1:
        constant = float(y[0])

        def evaluate(query: object) -> FloatArray:
            query_array = np.asarray(query, dtype=np.float64)
            return np.full(query_array.shape, constant, dtype=np.float64)

        return evaluate
    return cast(Interpolator, PchipInterpolator(x, y, **options))


@dataclass(frozen=True, slots=True)
class MappingResult:
    """Measures and optional metadata returned by a bottom-up mapping."""

    performance: FloatArray | None
    physical_feasibility: FloatArray | None = None
    metadata: MappingMetadata | None = None

    def __post_init__(self) -> None:
        row_count: int | None = None
        for name in ("performance", "physical_feasibility"):
            value = getattr(self, name)
            if value is None:
                continue
            array = as_samples(value, name=name)
            if row_count is not None and array.shape[0] != row_count:
                raise ValueError("mapping result arrays must have equal row counts")
            row_count = array.shape[0]
            object.__setattr__(self, name, array)

    @property
    def performance_measure(self) -> FloatArray | None:
        """Compatibility alias for the performance array."""

        return self.performance

    @property
    def physical_feasibility_measure(self) -> FloatArray | None:
        """Compatibility alias for the physical-feasibility array."""

        return self.physical_feasibility


class BottomUpMapping(Protocol):
    """Protocol for mappings from design samples to system measures."""

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Evaluate a sample-major design array."""


@dataclass(frozen=True, slots=True)
class CallableMappingOutput:
    """Additional outputs returned by a mapping with a separate feasibility call."""

    system_output: object | None
    physical_feasibility_output: object | None


@dataclass(slots=True)
class CallableMapping:
    """Wrap ordinary Python callables as a :class:`BottomUpMapping`.

    ``parameters`` may be passed as one object, expanded positional arguments,
    or omitted. A separate feasibility function is used when the system
    function does not itself return a feasibility measure.
    """

    system_function: SystemFunction
    parameters: object = None
    parameter_mode: str = "omit"
    feasibility_function: SystemFunction | None = None
    default_feasibility: object | None = None
    feasibility_parameters: object | None = None
    feasibility_parameter_mode: str | None = None

    def __post_init__(self) -> None:
        """Validate callbacks and call modes at the construction boundary."""

        if not callable(self.system_function):
            raise TypeError("system_function must be callable")
        if self.feasibility_function is not None and not callable(self.feasibility_function):
            raise TypeError("feasibility_function must be callable when supplied")
        _validate_parameter_mode(self.parameter_mode, "parameter_mode")
        if self.feasibility_parameter_mode is not None:
            _validate_parameter_mode(
                self.feasibility_parameter_mode,
                "feasibility_parameter_mode",
            )

    def response(self, design_sample: FloatArray) -> MappingResult:
        samples = as_samples(design_sample)
        system_value = self._invoke(self.system_function, samples)
        result = _coerce_mapping_result(system_value, samples.shape[0])
        if result.physical_feasibility is not None:
            return result
        if self.feasibility_function is None:
            feasibility = _repeat_default(
                self.default_feasibility,
                samples.shape[0],
                "default_feasibility",
            )
            return MappingResult(result.performance, feasibility, result.metadata)
        feasibility_value = self._invoke_feasibility(self.feasibility_function, samples)
        feasibility, feasibility_output = _coerce_feasibility_result(
            feasibility_value,
            samples.shape[0],
        )
        return MappingResult(
            result.performance,
            feasibility,
            CallableMappingOutput(result.metadata, feasibility_output),
        )

    def _invoke(self, function: SystemFunction, samples: FloatArray) -> object:
        return _invoke_with_parameters(function, samples, self.parameters, self.parameter_mode)

    def _invoke_feasibility(self, function: SystemFunction, samples: FloatArray) -> object:
        parameters = (
            self.parameters if self.feasibility_parameters is None else self.feasibility_parameters
        )
        mode = (
            self.parameter_mode
            if self.feasibility_parameter_mode is None
            else self.feasibility_parameter_mode
        )
        return _invoke_with_parameters(function, samples, parameters, mode)


def _coerce_mapping_result(value: object, n_sample: int) -> MappingResult:
    if isinstance(value, MappingResult):
        result = value
    elif isinstance(value, tuple):
        if len(value) == 2:
            result = MappingResult(
                _coerce_measure(value[0], n_sample, "performance"),
                _coerce_optional_measure(value[1], n_sample, "physical_feasibility"),
            )
        elif len(value) == 3:
            result = MappingResult(
                _coerce_measure(value[0], n_sample, "performance"),
                _coerce_optional_measure(value[1], n_sample, "physical_feasibility"),
                value[2],
            )
        else:
            raise ValueError("mapping tuple results must contain two or three values")
    else:
        result = MappingResult(_coerce_measure(value, n_sample, "performance"))
    for array in (result.performance, result.physical_feasibility):
        if array is not None and array.shape[0] != n_sample:
            raise ValueError("mapping output must contain one row per design sample")
    return result


def _coerce_feasibility_result(
    value: object,
    n_sample: int,
) -> tuple[FloatArray, object | None]:
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("a feasibility function tuple must contain measure and output")
        return _coerce_measure(value[0], n_sample, "physical_feasibility"), value[1]
    return _coerce_measure(value, n_sample, "physical_feasibility"), None


def _repeat_default(value: object | None, n_sample: int, name: str) -> FloatArray | None:
    if value is None or np.asarray(value).size == 0:
        return None
    unconverted = np.asarray(value)
    if np.iscomplexobj(unconverted):
        raise ValueError(f"{name} must contain real values")
    row = np.asarray(unconverted, dtype=np.float64).reshape(1, -1)
    if np.any(~np.isfinite(row)):
        raise ValueError(f"{name} must contain only finite values")
    return np.repeat(row, n_sample, axis=0)


def _invoke_with_parameters(
    function: SystemFunction,
    samples: FloatArray,
    parameters: object,
    parameter_mode: str,
) -> object:
    mode = _validate_parameter_mode(parameter_mode, "parameter_mode")
    if mode == "omit":
        return function(samples)
    if mode == "single":
        return function(samples, parameters)
    if mode == "expand":
        if parameters is None:
            return function(samples)
        if isinstance(parameters, Mapping):
            return function(samples, **dict(parameters))
        if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes, bytearray)):
            return function(samples, *parameters)
        raise TypeError("expanded parameters must be a mapping or non-string sequence")
    raise AssertionError("validated parameter modes are exhaustive")


def _validate_parameter_mode(value: object, name: str) -> str:
    """Return a normalized supported callable-parameter mode."""

    if not isinstance(value, str):
        raise TypeError(f"{name} must be text")
    mode = value.casefold()
    if mode not in {"single", "expand", "omit"}:
        raise ValueError(f"{name} must be 'single', 'expand', or 'omit'")
    return mode


def _coerce_optional_measure(value: object, n_sample: int, name: str) -> FloatArray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.size == 0:
        return None
    return _coerce_measure(array, n_sample, name)


def _coerce_measure(value: object, n_sample: int, name: str) -> FloatArray:
    unconverted = np.asarray(value)
    if np.iscomplexobj(unconverted):
        raise ValueError(f"{name} must contain real values")
    array = np.asarray(unconverted, dtype=np.float64)
    if array.ndim == 0:
        if n_sample != 1:
            raise ValueError(f"{name} scalar is only valid for one design sample")
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        if array.size == n_sample:
            array = array.reshape(n_sample, 1)
        elif n_sample == 1:
            array = array.reshape(1, -1)
        else:
            raise ValueError(f"{name} must contain one row per design sample")
    return as_samples(array, name=name)


class Predictor(Protocol):
    """Minimal predictive-model protocol used by :class:`SurrogateMapping`."""

    def predict(self, design_sample: FloatArray) -> object:
        """Predict measures for a sample-major design array."""


@dataclass(frozen=True, slots=True)
class SurrogateMappingOutput:
    """Prediction details returned by performance and feasibility models."""

    performance_output: object | None
    physical_feasibility_output: object | None


@dataclass(slots=True)
class SurrogateMapping:
    """Bottom-up mapping backed by independent predictive models."""

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    feasibility_model: Predictor | Callable[[FloatArray], object] | None = None
    default_performance: object | None = None
    default_feasibility: object | None = None

    def response(self, design_sample: FloatArray) -> MappingResult:
        samples = as_samples(design_sample)
        performance, performance_output = self._prediction_or_default(
            self.performance_model, self.default_performance, samples, "performance"
        )
        feasibility, feasibility_output = self._prediction_or_default(
            self.feasibility_model, self.default_feasibility, samples, "physical_feasibility"
        )
        return MappingResult(
            performance,
            feasibility,
            SurrogateMappingOutput(performance_output, feasibility_output),
        )

    @staticmethod
    def _prediction_or_default(
        model: Predictor | Callable[[FloatArray], object] | None,
        default: object | None,
        samples: FloatArray,
        name: str,
    ) -> tuple[FloatArray | None, object | None]:
        if model is not None:
            prediction = model(samples) if callable(model) else model.predict(samples)
            prediction_output = prediction
            if isinstance(prediction, tuple):
                if len(prediction) != 2:
                    raise ValueError("a surrogate prediction tuple must contain value and output")
                prediction, prediction_output = prediction
            if hasattr(prediction, "mean") and not isinstance(prediction, np.ndarray):
                prediction = prediction.mean
            return _coerce_measure(prediction, samples.shape[0], name), prediction_output
        return _repeat_default(default, samples.shape[0], f"default_{name}"), None


@dataclass(frozen=True, slots=True)
class FixedVariableDesignData:
    """Optional full-design data transformed to the free-variable representation."""

    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: tuple[IntArray, ...]


@dataclass(slots=True)
class FixedVariableMapping:
    """Expose only the free columns of another mapping."""

    mapping: BottomUpMapping
    n_dimension: int
    fixed_indices: object
    fixed_values: object

    def __post_init__(self) -> None:
        if (
            isinstance(self.n_dimension, (bool, np.bool_))
            or not isinstance(self.n_dimension, (int, np.integer))
            or self.n_dimension <= 0
        ):
            raise ValueError("n_dimension must be a positive integer")
        indices = _index_vector(self.fixed_indices, "fixed_indices")
        values = as_vector(self.fixed_values, name="fixed_values", size=indices.size)
        if np.any(indices < 0) or np.any(indices >= self.n_dimension):
            raise ValueError("fixed indices are outside the full design dimension")
        if np.unique(indices).size != indices.size:
            raise ValueError("fixed indices must be unique")
        self.fixed_indices = indices
        self.fixed_values = values

    @property
    def free_indices(self) -> IntArray:
        """Indices exposed by this mapping."""

        fixed_indices = cast(IntArray, self.fixed_indices)
        return np.asarray(
            np.setdiff1d(
                np.arange(self.n_dimension, dtype=np.int64),
                fixed_indices,
                assume_unique=True,
            ),
            dtype=np.int64,
        )

    def expand(self, design_sample: FloatArray) -> FloatArray:
        """Reconstruct the full design array."""

        samples = as_samples(design_sample)
        if samples.shape[1] != self.free_indices.size:
            raise ValueError("sample width does not match the number of free variables")
        full = np.empty((samples.shape[0], self.n_dimension), dtype=np.float64)
        full[:, self.free_indices] = samples
        full[:, cast(IntArray, self.fixed_indices)] = np.asarray(self.fixed_values)
        return full

    def response(self, design_sample: FloatArray) -> MappingResult:
        return self.mapping.response(self.expand(design_sample))

    def reduce_bounds(self, lower: object, upper: object) -> tuple[FloatArray, FloatArray]:
        """Remove fixed entries from full-design bounds."""

        lower_array = as_vector(lower, name="lower", size=self.n_dimension)
        upper_array = as_vector(upper, name="upper", size=self.n_dimension)
        return lower_array[self.free_indices], upper_array[self.free_indices]

    @classmethod
    def from_mask(
        cls,
        mapping: BottomUpMapping,
        is_fixed_variable: object,
        fixed_values: object,
    ) -> FixedVariableMapping:
        """Construct a fixed-variable mapping from a Boolean mask."""

        mask = np.asarray(is_fixed_variable)
        if mask.ndim != 1 or mask.dtype != np.bool_ or mask.size == 0:
            raise ValueError("is_fixed_variable must be a non-empty boolean vector")
        return cls(mapping, mask.size, np.flatnonzero(mask), fixed_values)

    def transform_design_data(
        self,
        *,
        lower_bound: object | None = None,
        upper_bound: object | None = None,
        initial_design: object | None = None,
        component_indices: Sequence[object] = (),
    ) -> FixedVariableDesignData:
        """Remove fixed variables from bounds, an initial design, and component groups."""

        def reduced(value: object | None, name: str) -> FloatArray | None:
            if value is None or np.asarray(value).size == 0:
                return None
            return as_vector(value, name=name, size=self.n_dimension)[self.free_indices]

        forward = np.full(self.n_dimension, -1, dtype=np.int64)
        forward[self.free_indices] = np.arange(self.free_indices.size, dtype=np.int64)
        transformed_components: list[IntArray] = []
        for component in component_indices:
            indices = _index_vector(component, "component_indices")
            if np.any(indices < 0) or np.any(indices >= self.n_dimension):
                raise ValueError("component indices are outside the full design dimension")
            converted = forward[indices]
            transformed_components.append(np.asarray(converted[converted >= 0], dtype=np.int64))
        return FixedVariableDesignData(
            reduced(lower_bound, "lower_bound"),
            reduced(upper_bound, "upper_bound"),
            reduced(initial_design, "initial_design"),
            tuple(transformed_components),
        )


def _index_vector(value: object, name: str) -> IntArray:
    """Validate one vector of zero-based integer indices without truncation."""

    array = np.asarray(value)
    if (
        np.iscomplexobj(array)
        or array.dtype == np.bool_
        or not np.issubdtype(array.dtype, np.number)
        or array.ndim > 1
        or np.any(~np.isfinite(array))
        or np.any(array != np.trunc(array))
    ):
        raise ValueError(f"{name} must contain finite integer indices")
    return np.asarray(array, dtype=np.int64).reshape(-1)


@dataclass(frozen=True, slots=True)
class ContinuousMappingSetup:
    """Continuous mapping and design data expanded over its free stencils."""

    mapping: ContinuousVariableMapping
    functional_bounds: FloatArray
    initial_design: FloatArray
    component_indices: tuple[IntArray, ...]


@dataclass(slots=True)
class ContinuousVariableMapping:
    """Convert discretized variables into PCHIP functions before evaluation."""

    system_function: BottomUpMapping | Callable[[object], object]
    parameter_points: tuple[FloatArray, ...]
    fixed_points: tuple[tuple[FloatArray, FloatArray], ...] | None = None
    interpolator_factory: InterpolatorFactory = _default_interpolator_factory
    interpolation_options: Mapping[str, object] = field(
        default_factory=lambda: {"extrapolate": True}
    )

    def __post_init__(self) -> None:
        points = tuple(as_vector(value, name="parameter_points") for value in self.parameter_points)
        if not points or any(value.size < 1 or np.any(np.diff(value) <= 0.0) for value in points):
            raise ValueError("each continuous variable needs increasing parameter points")
        self.parameter_points = points
        if self.fixed_points is None:
            self.fixed_points = tuple(
                (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)) for _ in points
            )
        if len(self.fixed_points) != len(points):
            raise ValueError("fixed_points must contain one pair per continuous variable")
        validated_fixed: list[tuple[FloatArray, FloatArray]] = []
        for fixed_x, fixed_y in self.fixed_points:
            x = as_vector(fixed_x, name="fixed_x")
            y = as_vector(fixed_y, name="fixed_y", size=x.size)
            validated_fixed.append((x, y))
        self.fixed_points = tuple(validated_fixed)
        self.interpolation_options = dict(self.interpolation_options)

    @property
    def n_discrete_values(self) -> int:
        """Total number of exposed discretized variables."""

        return sum(points.size for points in self.parameter_points)

    def response(self, design_sample: FloatArray) -> MappingResult:
        samples = as_samples(design_sample)
        if samples.shape[1] != self.n_discrete_values:
            raise ValueError("sample width does not match the discretization")
        fixed_points = self.fixed_points
        if fixed_points is None:
            raise RuntimeError("continuous-variable fixed points were not initialized")
        functional_samples: list[tuple[Callable[[object], FloatArray], ...]] = []
        for row in samples:
            functions: list[Callable[[object], FloatArray]] = []
            start = 0
            for index, points in enumerate(self.parameter_points):
                values = row[start : start + points.size]
                start += points.size
                fixed_x, fixed_y = fixed_points[index]
                x = np.concatenate((points, as_vector(fixed_x, name="fixed_x")))
                y = np.concatenate((values, as_vector(fixed_y, name="fixed_y")))
                order = np.argsort(x, kind="stable")
                x, y = x[order], y[order]
                if np.unique(x).size != x.size:
                    raise ValueError("fixed and variable interpolation points must be unique")
                interpolator = self.interpolator_factory(
                    x,
                    y,
                    **dict(self.interpolation_options),
                )
                if not callable(interpolator):
                    raise TypeError("interpolator_factory must return a callable")
                functions.append(_wrap_interpolator(interpolator))
            functional_samples.append(tuple(functions))
        if hasattr(self.system_function, "response"):
            return cast(BottomUpMapping, self.system_function).response(
                cast(FloatArray, functional_samples)
            )
        raw = self.system_function(functional_samples)
        return _coerce_mapping_result(raw, samples.shape[0])

    @classmethod
    def from_design_spaces(
        cls,
        system_function: BottomUpMapping | Callable[[object], object],
        base_variable_bounds: object,
        functional_bounds: object,
        initial_design: object,
        *,
        component_indices: Sequence[object] = (),
        number_of_stencils: int | Sequence[int] = 1,
        fixed_point_locations: object | None = None,
        fixed_point_values: object | None = None,
        interpolator_factory: InterpolatorFactory = _default_interpolator_factory,
        interpolation_options: Mapping[str, object] | None = None,
    ) -> ContinuousMappingSetup:
        """Build a mapping and expand bounds, initial values, and component indices."""

        base_bounds = _as_two_by_n(base_variable_bounds, "base_variable_bounds")
        value_bounds = _as_two_by_n(functional_bounds, "functional_bounds")
        if value_bounds.shape != base_bounds.shape:
            raise ValueError("base-variable and functional bounds must have equal shapes")
        if np.any(~np.isfinite(base_bounds)) or np.any(base_bounds[0] >= base_bounds[1]):
            raise ValueError("base-variable bounds must be finite and strictly ordered")
        initial = as_vector(initial_design, name="initial_design", size=base_bounds.shape[1])
        stencil_count = _coerce_stencil_count(number_of_stencils, base_bounds.shape[1])
        parameter_points = tuple(
            (
                np.asarray([base_bounds[1, index]], dtype=np.float64)
                if stencil_count[index] == 1
                else np.linspace(
                    base_bounds[0, index],
                    base_bounds[1, index],
                    stencil_count[index],
                )
            )
            for index in range(base_bounds.shape[1])
        )
        fixed_points = _coerce_fixed_point_matrices(
            fixed_point_locations,
            fixed_point_values,
            base_bounds.shape[1],
        )
        mapping = cls(
            system_function,
            parameter_points,
            fixed_points,
            interpolator_factory,
            {"extrapolate": True} if interpolation_options is None else interpolation_options,
        )
        expanded_bounds = np.repeat(value_bounds, stencil_count, axis=1)
        expanded_initial = np.repeat(initial, stencil_count)
        offsets = np.concatenate(([0], np.cumsum(stencil_count)))
        expanded_components: list[IntArray] = []
        for component in component_indices:
            indices = np.asarray(component, dtype=np.int64).reshape(-1)
            if np.any(indices < 0) or np.any(indices >= base_bounds.shape[1]):
                raise ValueError("component indices are outside the functional design dimension")
            converted = (
                np.concatenate(
                    [
                        np.arange(offsets[index], offsets[index + 1], dtype=np.int64)
                        for index in indices
                    ]
                )
                if indices.size
                else np.empty(0, dtype=np.int64)
            )
            expanded_components.append(np.asarray(converted, dtype=np.int64))
        return ContinuousMappingSetup(
            mapping,
            expanded_bounds,
            expanded_initial,
            tuple(expanded_components),
        )


def _wrap_interpolator(
    interpolator: Callable[[object], object],
) -> Callable[[object], FloatArray]:
    def evaluate(query: object) -> FloatArray:
        return np.asarray(interpolator(query), dtype=np.float64)

    return evaluate


def _as_two_by_n(value: object, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (2, n_variables)")
    return array


def _coerce_stencil_count(value: int | Sequence[int], n_dimension: int) -> IntArray:
    if isinstance(value, int) and not isinstance(value, bool):
        result = np.full(n_dimension, value, dtype=np.int64)
    else:
        raw = np.asarray(value)
        if raw.ndim != 1 or raw.size != n_dimension or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("number_of_stencils must contain one integer per variable")
        result = np.asarray(raw, dtype=np.int64)
    if np.any(result <= 0):
        raise ValueError("number_of_stencils must be positive")
    return result


def _coerce_fixed_point_matrices(
    locations: object | None,
    values: object | None,
    n_dimension: int,
) -> tuple[tuple[FloatArray, FloatArray], ...]:
    if locations is None or np.asarray(locations).size == 0:
        if values is not None and np.asarray(values).size:
            raise ValueError("fixed_point_values require fixed_point_locations")
        return tuple(
            (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
            for _ in range(n_dimension)
        )
    location_array = np.asarray(locations, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    if (
        location_array.ndim != 2
        or location_array.shape[1] != n_dimension
        or value_array.shape != location_array.shape
    ):
        raise ValueError("fixed-point locations and values must be equal row-by-variable arrays")
    result: list[tuple[FloatArray, FloatArray]] = []
    for index in range(n_dimension):
        present = ~np.isnan(location_array[:, index])
        selected_values = value_array[present, index]
        if np.any(~np.isfinite(selected_values)):
            raise ValueError("values for present fixed points must be finite")
        result.append((location_array[present, index], selected_values))
    return tuple(result)
