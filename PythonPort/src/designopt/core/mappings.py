"""Composable bottom-up mappings for design evaluations.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from scipy.interpolate import PchipInterpolator

from designopt.core._arrays import FloatArray, IntArray, as_samples, as_vector

type MappingMetadata = object
type SystemFunction = Callable[..., object]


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


@dataclass(slots=True)
class CallableMapping:
    """Wrap ordinary Python callables as a :class:`BottomUpMapping`.

    ``parameters`` may be passed as one object, expanded positional arguments,
    or omitted. A separate feasibility function overrides a feasibility value
    returned by the system function.
    """

    system_function: SystemFunction
    parameters: object = None
    parameter_mode: str = "omit"
    feasibility_function: SystemFunction | None = None

    def response(self, design_sample: FloatArray) -> MappingResult:
        samples = as_samples(design_sample)
        system_value = self._invoke(self.system_function, samples)
        result = _coerce_mapping_result(system_value, samples.shape[0])
        if self.feasibility_function is None:
            return result
        feasibility_value = self._invoke(self.feasibility_function, samples)
        feasibility = _coerce_measure(feasibility_value, samples.shape[0], "physical_feasibility")
        return MappingResult(result.performance, feasibility, result.metadata)

    def _invoke(self, function: SystemFunction, samples: FloatArray) -> object:
        mode = self.parameter_mode.casefold()
        if mode == "omit":
            return function(samples)
        if mode == "single":
            return function(samples, self.parameters)
        if mode == "expand":
            if self.parameters is None:
                return function(samples)
            if isinstance(self.parameters, Mapping):
                return function(samples, **dict(self.parameters))
            if isinstance(self.parameters, Sequence) and not isinstance(
                self.parameters, (str, bytes, bytearray)
            ):
                return function(samples, *self.parameters)
            raise TypeError("expanded parameters must be a mapping or non-string sequence")
        raise ValueError("parameter_mode must be 'single', 'expand', or 'omit'")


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


def _coerce_optional_measure(value: object, n_sample: int, name: str) -> FloatArray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.size == 0:
        return None
    return _coerce_measure(array, n_sample, name)


def _coerce_measure(value: object, n_sample: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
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


@dataclass(slots=True)
class SurrogateMapping:
    """Bottom-up mapping backed by independent predictive models."""

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    feasibility_model: Predictor | Callable[[FloatArray], object] | None = None
    default_performance: object | None = None
    default_feasibility: object | None = None

    def response(self, design_sample: FloatArray) -> MappingResult:
        samples = as_samples(design_sample)
        performance = self._prediction_or_default(
            self.performance_model, self.default_performance, samples, "performance"
        )
        feasibility = self._prediction_or_default(
            self.feasibility_model, self.default_feasibility, samples, "physical_feasibility"
        )
        return MappingResult(performance, feasibility)

    @staticmethod
    def _prediction_or_default(
        model: Predictor | Callable[[FloatArray], object] | None,
        default: object | None,
        samples: FloatArray,
        name: str,
    ) -> FloatArray | None:
        if model is not None:
            prediction = model(samples) if callable(model) else model.predict(samples)
            if hasattr(prediction, "mean") and not isinstance(prediction, np.ndarray):
                prediction = prediction.mean
            return _coerce_measure(prediction, samples.shape[0], name)
        if default is None or np.asarray(default).size == 0:
            return None
        row = np.asarray(default, dtype=np.float64).reshape(1, -1)
        return np.repeat(row, samples.shape[0], axis=0)


@dataclass(slots=True)
class FixedVariableMapping:
    """Expose only the free columns of another mapping."""

    mapping: BottomUpMapping
    n_dimension: int
    fixed_indices: object
    fixed_values: object

    def __post_init__(self) -> None:
        if self.n_dimension <= 0:
            raise ValueError("n_dimension must be positive")
        indices = np.asarray(self.fixed_indices, dtype=np.int64).reshape(-1)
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


@dataclass(slots=True)
class ContinuousVariableMapping:
    """Convert discretized variables into PCHIP functions before evaluation."""

    system_function: Callable[[list[tuple[Callable[[object], FloatArray], ...]]], object]
    parameter_points: tuple[FloatArray, ...]
    fixed_points: tuple[tuple[FloatArray, FloatArray], ...] | None = None

    def __post_init__(self) -> None:
        points = tuple(as_vector(value, name="parameter_points") for value in self.parameter_points)
        if not points or any(value.size < 2 or np.any(np.diff(value) <= 0.0) for value in points):
            raise ValueError(
                "each continuous variable needs at least two increasing parameter points"
            )
        self.parameter_points = points
        if self.fixed_points is None:
            self.fixed_points = tuple(
                (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)) for _ in points
            )
        if len(self.fixed_points) != len(points):
            raise ValueError("fixed_points must contain one pair per continuous variable")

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
                interpolator = PchipInterpolator(x, y, extrapolate=True)
                functions.append(_wrap_interpolator(interpolator))
            functional_samples.append(tuple(functions))
        return _coerce_mapping_result(self.system_function(functional_samples), samples.shape[0])


def _wrap_interpolator(
    interpolator: Callable[[object], object],
) -> Callable[[object], FloatArray]:
    def evaluate(query: object) -> FloatArray:
        return np.asarray(interpolator(query), dtype=np.float64)

    return evaluate
