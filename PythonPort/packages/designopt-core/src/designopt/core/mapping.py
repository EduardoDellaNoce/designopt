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

from designopt.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
    as_vector,
)
from designopt.core.geometry.box import Box
from designopt.core.resources import ResourceBudgetPolicy

type MappingMetadata = object
type SystemFunction = Callable[..., object]
type Interpolator = Callable[[object], object]
type InterpolatorFactory = Callable[..., Interpolator]
type FunctionalDesignBatch = Sequence[tuple[Callable[[object], FloatArray], ...]]


def _default_interpolator_factory(
    x: FloatArray,
    y: FloatArray,
    **options: object,
) -> Interpolator:
    """Create a constant or shape-preserving interpolator for one variable.

    A single support point produces a constant function. Two or more points
    are passed to :class:`scipy.interpolate.PchipInterpolator` together with
    ``options``.
    """

    if x.size == 1:
        constant = float(y[0])

        def evaluate(query: object) -> FloatArray:
            """Return the constant support value with the query shape.

            Parameters
            ----------
            query : array_like
                Coordinates whose shape determines the output shape; their
                values do not affect a single-point interpolant.

            Returns
            -------
            numpy.ndarray
                Floating-point array filled with the sole support value and
                shaped like ``query``.
            """
            query_array = as_float_array(query, name="interpolation query")
            return np.full(query_array.shape, constant, dtype=np.float64)

        return evaluate
    return cast(Interpolator, PchipInterpolator(x, y, **options))


@dataclass(frozen=True, slots=True, eq=False)
class MappingResult(ImmutableArrayRecord):
    """Measures and optional metadata returned by a bottom-up mapping.

    Parameters
    ----------
    performance : array_like or None
        Finite sample-major performance measures.
    physical_feasibility : array_like or None, optional
        Finite sample-major feasibility measures with the same number of rows
        as ``performance`` when both are present.
    metadata : object, optional
        Uninterpreted model output retained for downstream consumers.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None = None
    metadata: MappingMetadata | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate the measure matrices and their common sample count."""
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
        ImmutableArrayRecord.__post_init__(self)

    @property
    def performance_measure(self) -> FloatArray | None:
        """Return ``performance`` under its older property name.

        Returns
        -------
        numpy.ndarray or None
            Sample-major performance measures, or ``None`` when that channel
            was not produced.
        """

        return self.performance

    @property
    def physical_feasibility_measure(self) -> FloatArray | None:
        """Return ``physical_feasibility`` under its compatibility name.

        Returns
        -------
        numpy.ndarray or None
            Sample-major physical-feasibility measures, or ``None`` when that
            channel was not produced.
        """

        return self.physical_feasibility


class BottomUpMapping(Protocol):
    """Structural protocol for mappings from designs to system measures."""

    def response(self, design_sample: FloatArray, /) -> MappingResult:
        """Evaluate a sample-major design array.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Positional-only design matrix of shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Performance and optional feasibility measures for every row.
        """


@dataclass(frozen=True, slots=True, eq=False)
class CallableMappingOutput(ImmutableArrayRecord):
    """Additional outputs from separate system and feasibility calls.

    Parameters
    ----------
    system_output, physical_feasibility_output : object or None
        Borrowed opaque auxiliary values returned by the corresponding
        callback. Each value is compared by identity.
    """

    system_output: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_output: object | None = field(metadata={"immutable": "opaque"})


@dataclass(slots=True)
class CallableMapping:
    """Wrap ordinary Python callables as a :class:`BottomUpMapping`.

    Parameters
    ----------
    system_function : callable
        Vectorized callable receiving a sample-major design array.
    parameters : object, optional
        Parameter payload forwarded according to ``parameter_mode``.
    parameter_mode : {"omit", "single", "expand"}, default="omit"
        Omit parameters, pass them as one positional object, or expand a
        sequence/mapping into positional/keyword arguments.
    feasibility_function : callable, optional
        Separate callback used only when ``system_function`` does not return a
        feasibility measure.
    default_feasibility : array_like, optional
        Row repeated for each sample when no feasibility callback or system
        feasibility result is available.
    feasibility_parameters : object, optional
        Parameter payload for ``feasibility_function``. ``None`` reuses
        ``parameters``.
    feasibility_parameter_mode : {"omit", "single", "expand"}, optional
        Feasibility call mode. ``None`` reuses ``parameter_mode``.

    Notes
    -----
    A system callback may return a performance array, ``(performance,
    feasibility)``, ``(performance, feasibility, metadata)``, or a
    :class:`MappingResult`.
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
        """Evaluate the configured callbacks for a design batch.

        Parameters
        ----------
        design_sample : array_like
            Finite design matrix with shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Coerced measures and auxiliary callback outputs.

        Raises
        ------
        ValueError
            If a callback result does not contain one finite row per sample.
        """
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
        """Invoke the main system callback with its configured parameters."""
        return _invoke_with_parameters(function, samples, self.parameters, self.parameter_mode)

    def _invoke_feasibility(self, function: SystemFunction, samples: FloatArray) -> object:
        """Invoke the feasibility callback with inherited or explicit options."""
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
    """Normalize supported callback return forms to :class:`MappingResult`."""
    if isinstance(value, MappingResult):
        result = value
    elif isinstance(value, tuple):
        if len(value) == 2:
            result = MappingResult(
                _coerce_optional_measure(value[0], n_sample, "performance"),
                _coerce_optional_measure(value[1], n_sample, "physical_feasibility"),
            )
        elif len(value) == 3:
            result = MappingResult(
                _coerce_optional_measure(value[0], n_sample, "performance"),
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
    """Split a feasibility callback value into its measure and auxiliary output."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("a feasibility function tuple must contain measure and output")
        return _coerce_measure(value[0], n_sample, "physical_feasibility"), value[1]
    return _coerce_measure(value, n_sample, "physical_feasibility"), None


def _repeat_default(value: object | None, n_sample: int, name: str) -> FloatArray | None:
    """Repeat a finite default row for every sample, preserving absent defaults."""
    if value is None or np.asarray(value).size == 0:
        return None
    row = as_float_array(value, name=name).reshape(1, -1)
    if np.any(~np.isfinite(row)):
        raise ValueError(f"{name} must contain only finite values")
    return np.repeat(row, n_sample, axis=0)


def _invoke_with_parameters(
    function: SystemFunction,
    samples: FloatArray,
    parameters: object,
    parameter_mode: str,
) -> object:
    """Invoke a callback according to the omit, single, or expand call mode."""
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
    """Return a normalized supported callable-parameter mode.

    Raises
    ------
    TypeError
        If ``value`` is not text.
    ValueError
        If it is not ``"single"``, ``"expand"``, or ``"omit"``.
    """

    if not isinstance(value, str):
        raise TypeError(f"{name} must be text")
    mode = value.casefold()
    if mode not in {"single", "expand", "omit"}:
        raise ValueError(f"{name} must be 'single', 'expand', or 'omit'")
    return mode


def _coerce_optional_measure(value: object, n_sample: int, name: str) -> FloatArray | None:
    """Normalize a supplied channel, preserving known empty matrix axes."""
    if value is None:
        return None
    return _coerce_measure(value, n_sample, name)


def _coerce_measure(value: object, n_sample: int, name: str) -> FloatArray:
    """Coerce a finite callback measure to a sample-major matrix."""
    array = as_float_array(value, name=name)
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
    result = as_samples(array, name=name)
    if result.shape[0] != n_sample:
        raise ValueError(f"{name} must contain one row per design sample")
    return result


class Predictor(Protocol):
    """Minimal predictive-model protocol used by :class:`SurrogateMapping`."""

    def predict(self, design_sample: FloatArray, /) -> object:
        """Predict measures for a sample-major design array.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Finite design matrix with shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        object
            A measure array, ``(measure, output)`` pair, or prediction object
            exposing its measure array through a ``mean`` attribute.

        Returns may be a value array, ``(value, output)``, or an object exposing
        a ``mean`` attribute.
        """


@dataclass(frozen=True, slots=True, eq=False)
class SurrogateMappingOutput(ImmutableArrayRecord):
    """Prediction details returned by performance and feasibility models.

    Parameters
    ----------
    performance_output, physical_feasibility_output : object or None
        Borrowed opaque model results retained alongside their coerced mean
        arrays. Each result is compared by identity.
    """

    performance_output: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_output: object | None = field(metadata={"immutable": "opaque"})


@dataclass(slots=True)
class SurrogateMapping:
    """Bottom-up mapping backed by independent predictive models.

    Parameters
    ----------
    performance_model, feasibility_model : predictor or callable, optional
        Model exposing ``predict(samples)`` or callable receiving ``samples``.
    default_performance, default_feasibility : array_like, optional
        Rows repeated across samples when the corresponding model is absent.
    """

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    feasibility_model: Predictor | Callable[[FloatArray], object] | None = None
    default_performance: object | None = None
    default_feasibility: object | None = None

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Predict performance and feasibility for each design sample.

        Parameters
        ----------
        design_sample : array_like
            Design matrix of shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Predicted measures plus original model outputs as metadata.
        """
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
        """Return a model prediction or a repeated default measure."""
        if model is not None:
            prediction = model(samples) if callable(model) else model.predict(samples)
            prediction_output = prediction
            if isinstance(prediction, tuple):
                if len(prediction) != 2:
                    raise ValueError("a surrogate prediction tuple must contain value and output")
                prediction, prediction_output = prediction
            mean_value = getattr(prediction, "mean", None)
            if mean_value is not None and not callable(mean_value):
                prediction = mean_value
            return _coerce_measure(prediction, samples.shape[0], name), prediction_output
        return _repeat_default(default, samples.shape[0], f"default_{name}"), None


@dataclass(frozen=True, slots=True, eq=False)
class FixedVariableDesignData(ImmutableArrayRecord):
    """Full-design data transformed to the free-variable representation.

    Parameters are optional reduced lower/upper bounds, an optional reduced
    initial design, and zero-based component-index vectors with fixed entries
    removed and remaining indices renumbered.
    """

    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: tuple[IntArray, ...]


@dataclass(slots=True)
class FixedVariableMapping:
    """Expose only the free columns of another mapping.

    Parameters
    ----------
    mapping : BottomUpMapping
        Underlying mapping that accepts the complete design vector.
    n_dimension : int
        Number of variables in that complete design vector.
    fixed_indices : array_like of int
        Unique zero-based columns to reconstruct with fixed values.
    fixed_values : array_like
        One finite value per fixed index.
    """

    mapping: BottomUpMapping
    n_dimension: int
    fixed_indices: object
    fixed_values: object

    def __post_init__(self) -> None:
        """Validate the full dimension and fixed-variable specification."""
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
        """Return sorted zero-based indices exposed by this mapping.

        Returns
        -------
        numpy.ndarray
            One-dimensional integer array containing every non-fixed index in
            ascending order.
        """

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
        """Reconstruct the full design array.

        Parameters
        ----------
        design_sample : array_like
            Sample-major values for free variables only.

        Returns
        -------
        numpy.ndarray
            Full matrix with shape ``(n_samples, n_dimension)``.
        """

        samples = as_samples(design_sample)
        if samples.shape[1] != self.free_indices.size:
            raise ValueError("sample width does not match the number of free variables")
        full = np.empty((samples.shape[0], self.n_dimension), dtype=np.float64)
        full[:, self.free_indices] = samples
        full[:, cast(IntArray, self.fixed_indices)] = np.asarray(self.fixed_values)
        return full

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Expand free-variable samples and evaluate the underlying mapping.

        Parameters
        ----------
        design_sample : array_like
            Sample-major matrix containing only the free-variable columns.

        Returns
        -------
        MappingResult
            Result returned by the underlying mapping after fixed columns have
            been reconstructed.
        """
        expanded = self.expand(design_sample)
        return _coerce_mapping_result(self.mapping.response(expanded), expanded.shape[0])

    def reduce_bounds(self, lower: object, upper: object) -> tuple[FloatArray, FloatArray]:
        """Remove fixed entries from full-design bounds.

        Parameters
        ----------
        lower, upper : array_like
            Full-length bound vectors with ``n_dimension`` entries.

        Returns
        -------
        lower, upper : numpy.ndarray
            Bound vectors ordered by :attr:`free_indices`.
        """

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
        """Construct a fixed-variable mapping from a Boolean mask.

        Parameters
        ----------
        mapping : BottomUpMapping
            Mapping that consumes full design vectors.
        is_fixed_variable : array_like of bool
            Nonempty one-dimensional mask; true entries identify fixed
            variables and its length defines the full design dimension.
        fixed_values : array_like
            One finite value for each true mask entry, in mask order.

        Returns
        -------
        FixedVariableMapping
            Mapping configured with zero-based fixed indices derived from the
            mask.

        ``True`` entries identify fixed variables and the mask length defines
        the full design dimension.
        """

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
        """Transform full-design data to free-variable coordinates.

        Parameters
        ----------
        lower_bound, upper_bound, initial_design : array_like, optional
            Full-length vectors to reduce. ``None`` or an empty value remains
            absent.
        component_indices : sequence of array_like, optional
            Groups of zero-based full-design indices.

        Returns
        -------
        FixedVariableDesignData
            Reduced vectors and component groups. Empty groups are preserved.
        """

        def reduced(value: object | None, name: str) -> FloatArray | None:
            """Reduce one optional full-design vector.

            Parameters
            ----------
            value : array_like or None
                Full-design vector to subset. ``None`` and empty arrays denote
                unavailable data and remain absent.
            name : str
                Field name used in validation errors.

            Returns
            -------
            numpy.ndarray or None
                Values at :attr:`free_indices`, or ``None`` for absent input.
            """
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

    array = as_integer_array(value, name=name, minimum=0)
    if array.ndim > 1:
        raise ValueError(f"{name} must contain finite integer indices")
    return array.reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousMappingSetup(ImmutableArrayRecord):
    """Continuous mapping and design data expanded over free interpolation nodes.

    Parameters
    ----------
    mapping : ContinuousVariableMapping
        Constructed mapping from discrete values to callable functions.
    functional_bounds : numpy.ndarray
        Expanded lower/upper value bounds with shape
        ``(2, mapping.n_discrete_values)``.
    initial_design : numpy.ndarray
        Initial functional values repeated at the free interpolation nodes.
    component_indices : tuple of numpy.ndarray
        Component groups expanded into zero-based nodal-value indices.
    """

    mapping: ContinuousVariableMapping = field(metadata={"immutable": "opaque"})
    functional_bounds: FloatArray
    initial_design: FloatArray
    component_indices: tuple[IntArray, ...]


class FunctionalDesignMapping(Protocol):
    """Consumer of callable functional designs rather than numeric matrices."""

    def response(self, design_sample: FunctionalDesignBatch, /) -> MappingResult:
        """Evaluate one tuple of interpolation functions per design.

        Parameters
        ----------
        design_sample : sequence of tuples of callables
            Positional-only batch. Each tuple contains one real-valued
            interpolation function per functional variable.

        Returns
        -------
        MappingResult
            One measure row per functional design in each supplied channel.
        """


@dataclass(slots=True)
class ContinuousVariableMapping:
    """Convert discretized variables into interpolation functions before evaluation.

    Parameters
    ----------
    system_function : FunctionalDesignMapping or callable
        Consumer of a sequence containing one tuple of interpolation functions
        per design sample.
    parameter_points : tuple of array_like
        Strictly increasing free interpolation locations for each functional
        variable. Fixed constraints replace coincident free locations.
    fixed_points : tuple of ``(locations, values)``, optional
        Fixed interpolation constraints for each functional variable.
    interpolator_factory : callable, optional
        Factory called as ``factory(x, y, **interpolation_options)``.
    interpolation_options : mapping, optional
        Keyword options for the factory. PCHIP extrapolation is enabled by
        default.
    """

    system_function: FunctionalDesignMapping | Callable[[FunctionalDesignBatch], object]
    parameter_points: tuple[FloatArray, ...]
    fixed_points: tuple[tuple[FloatArray, FloatArray], ...] | None = None
    interpolator_factory: InterpolatorFactory = _default_interpolator_factory
    interpolation_options: Mapping[str, object] = field(
        default_factory=lambda: {"extrapolate": True}
    )

    def __post_init__(self) -> None:
        """Validate interpolation grids, fixed points, and options."""
        points = tuple(as_vector(value, name="parameter_points") for value in self.parameter_points)
        if not points or any(np.any(np.diff(value) <= 0.0) for value in points):
            raise ValueError("each continuous variable needs increasing parameter points")
        self.parameter_points = points
        if self.fixed_points is None:
            self.fixed_points = tuple(
                (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)) for _ in points
            )
        if len(self.fixed_points) != len(points):
            raise ValueError("fixed_points must contain one pair per continuous variable")
        validated_fixed: list[tuple[FloatArray, FloatArray]] = []
        remaining_free: list[FloatArray] = []
        for free_x, (fixed_x, fixed_y) in zip(points, self.fixed_points, strict=True):
            x = as_vector(fixed_x, name="fixed_x")
            y = as_vector(fixed_y, name="fixed_y", size=x.size)
            unique_x, first = np.unique(x, return_index=True)
            unique_y = y[first]
            for location, fixed_value in zip(unique_x, unique_y, strict=True):
                if np.any(y[x == location] != fixed_value):
                    raise ValueError("fixed_points contain contradictory values at one location")
            x, y = unique_x, unique_y
            free_x = free_x[~np.isin(free_x, x)]
            if free_x.size + x.size == 0:
                raise ValueError("each continuous variable needs free or fixed parameter points")
            remaining_free.append(free_x)
            validated_fixed.append((x, y))
        self.parameter_points = tuple(remaining_free)
        self.fixed_points = tuple(validated_fixed)
        self.interpolation_options = dict(self.interpolation_options)

    @property
    def n_discrete_values(self) -> int:
        """Return the total number of exposed free nodal values.

        Returns
        -------
        int
            Sum of the free parameter-point counts for all functional
            variables.
        """

        return sum(points.size for points in self.parameter_points)

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Build interpolation functions and evaluate the system mapping.

        Parameters
        ----------
        design_sample : array_like
            Finite matrix with one row per functional design and
            :attr:`n_discrete_values` columns.

        Returns
        -------
        MappingResult
            System measures for the generated tuple of interpolation
            functions, with one output row per input design.

        Each input row is partitioned according to ``parameter_points``. Fixed
        and free points are stably sorted before the interpolator is built.

        Raises
        ------
        ValueError
            If sample width differs from :attr:`n_discrete_values`.
        TypeError
            If the interpolator factory does not return a callable.
        """
        samples = as_samples(design_sample)
        if samples.shape[1] != self.n_discrete_values:
            raise ValueError("sample width does not match the discretization")
        fixed_points = self.fixed_points
        if fixed_points is None:
            raise RuntimeError("continuous-variable fixed points were not initialized")
        prepared: list[tuple[int, FloatArray, FloatArray, IntArray]] = []
        for points, (fixed_x, fixed_y) in zip(self.parameter_points, fixed_points, strict=True):
            x = np.concatenate((points, as_vector(fixed_x, name="fixed_x")))
            order = np.argsort(x, kind="stable")
            x = x[order]
            if np.unique(x).size != x.size:
                raise ValueError("fixed and variable interpolation points must be unique")
            prepared.append((points.size, x, as_vector(fixed_y, name="fixed_y"), order))
        interpolation_options = dict(self.interpolation_options)
        functional_samples: list[tuple[Callable[[object], FloatArray], ...]] = []
        for row in samples:
            functions: list[Callable[[object], FloatArray]] = []
            start = 0
            for count, x, fixed_y, order in prepared:
                values = row[start : start + count]
                start += count
                y = np.concatenate((values, fixed_y))[order]
                interpolator = self.interpolator_factory(
                    x.copy(),
                    y,
                    **interpolation_options,
                )
                if not callable(interpolator):
                    raise TypeError("interpolator_factory must return a callable")
                functions.append(_wrap_interpolator(interpolator))
            functional_samples.append(tuple(functions))
        raw: object
        if hasattr(self.system_function, "response"):
            raw = cast(FunctionalDesignMapping, self.system_function).response(functional_samples)
        else:
            raw = self.system_function(functional_samples)
        return _coerce_mapping_result(raw, samples.shape[0])

    @classmethod
    def from_design_spaces(
        cls,
        system_function: FunctionalDesignMapping | Callable[[FunctionalDesignBatch], object],
        base_variable_bounds: object,
        functional_bounds: object,
        initial_design: object,
        *,
        component_indices: Sequence[object] = (),
        number_of_free_interpolation_nodes: int | Sequence[int] | None = None,
        number_of_stencils: int | Sequence[int] | None = None,
        fixed_point_locations: object | None = None,
        fixed_point_values: object | None = None,
        interpolator_factory: InterpolatorFactory = _default_interpolator_factory,
        interpolation_options: Mapping[str, object] | None = None,
        resource_policy: ResourceBudgetPolicy | None = None,
    ) -> ContinuousMappingSetup:
        """Build a mapping and expand design data over interpolation nodes.

        Parameters
        ----------
        system_function : BottomUpMapping or callable
            Consumer of the generated interpolation functions.
        base_variable_bounds : array_like
            Finite, strictly ordered location bounds of shape
            ``(2, n_functional_variables)``.
        functional_bounds : array_like
            Lower/upper value bounds with the same shape.
        initial_design : array_like
            One initial value per functional variable.
        component_indices : sequence of array_like, optional
            Zero-based functional-variable groups to expand over interpolation
            nodes.
        number_of_free_interpolation_nodes : int or sequence of int, default=1
            Positive grid-node count per functional variable before fixed-node
            replacement. A count of one places the sole node at the midpoint.
        number_of_stencils : int or sequence of int, optional
            Compatibility alias for ``number_of_free_interpolation_nodes``.
        fixed_point_locations, fixed_point_values : array_like, optional
            Equal row-by-variable matrices. NaN locations mark absent fixed
            points; values at present locations must be finite.
        interpolator_factory, interpolation_options : optional
            Factory and keyword arguments used by the resulting mapping.
        resource_policy : ResourceBudgetPolicy, optional
            Bounds interpolation nodes and transformed design arrays before
            constructing any grid. Native interpolation workspace is opaque.

        Returns
        -------
        ContinuousMappingSetup
            Mapping plus expanded bounds, initial design, and component groups.
        """

        base_bounds = _as_two_by_n(base_variable_bounds, "base_variable_bounds")
        value_bounds = _as_two_by_n(functional_bounds, "functional_bounds")
        if value_bounds.shape != base_bounds.shape:
            raise ValueError("base-variable and functional bounds must have equal shapes")
        if np.any(~np.isfinite(base_bounds)) or np.any(base_bounds[0] >= base_bounds[1]):
            raise ValueError("base-variable bounds must be finite and strictly ordered")
        if np.any(np.isnan(value_bounds)) or np.any(value_bounds[0] > value_bounds[1]):
            raise ValueError("functional_bounds must be ordered and contain no NaN")
        initial = as_vector(initial_design, name="initial_design", size=base_bounds.shape[1])
        if np.any(initial < value_bounds[0]) or np.any(initial > value_bounds[1]):
            raise ValueError("initial_design must lie within functional_bounds")
        if number_of_free_interpolation_nodes is not None and number_of_stencils is not None:
            raise ValueError(
                "specify either number_of_free_interpolation_nodes or its "
                "compatibility alias number_of_stencils, not both"
            )
        node_count_input = (
            number_of_stencils
            if number_of_stencils is not None
            else number_of_free_interpolation_nodes
        )
        free_node_count = _coerce_free_interpolation_node_count(
            1 if node_count_input is None else node_count_input,
            base_bounds.shape[1],
        )
        policy = resource_policy or ResourceBudgetPolicy()
        total_nodes = sum(int(count) for count in free_node_count)
        policy.require_at_most(total_nodes, "maximum_samples", "functional interpolation nodes")
        policy.estimate_allocation(total_nodes, copies=8, operation="functional design arrays")
        parameter_points = tuple(
            Box(base_bounds[0, [index]], base_bounds[1, [index]]).interpolate(
                (
                    np.asarray([0.5])
                    if free_node_count[index] == 1
                    else np.linspace(0.0, 1.0, free_node_count[index])
                )[:, None]
            )[:, 0]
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
        free_node_count = np.asarray(
            [points.size for points in mapping.parameter_points], dtype=np.int64
        )
        expanded_bounds = np.repeat(value_bounds, free_node_count, axis=1)
        expanded_initial = np.repeat(initial, free_node_count)
        offsets = np.concatenate(([0], np.cumsum(free_node_count)))
        expanded_components: list[IntArray] = []
        for component in component_indices:
            indices = _index_vector(component, "component_indices")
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
    """Wrap an interpolator so every query result is a floating-point array."""

    def evaluate(query: object) -> FloatArray:
        """Evaluate and coerce one interpolation query.

        Parameters
        ----------
        query : array_like
            Coordinates forwarded unchanged to the wrapped interpolator.

        Returns
        -------
        numpy.ndarray
            Interpolated values converted to a floating-point array.
        """
        return as_float_array(interpolator(query), name="interpolation output")

    return evaluate


def _as_two_by_n(value: object, name: str) -> FloatArray:
    """Validate a nonempty numeric matrix with two bound rows."""
    array = as_float_array(value, name=name)
    if array.ndim != 2 or array.shape[0] != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (2, n_variables)")
    return array


def _coerce_free_interpolation_node_count(
    value: int | Sequence[int],
    n_dimension: int,
) -> IntArray:
    """Expand a positive free-node count to one integer per functional variable."""
    raw = as_integer_array(value, name="number_of_free_interpolation_nodes", minimum=1)
    result = np.full(n_dimension, int(raw), dtype=np.int64) if raw.ndim == 0 else raw
    if result.ndim != 1 or result.size != n_dimension:
        raise ValueError("number_of_free_interpolation_nodes must contain one integer per variable")
    if np.any(result <= 0):
        raise ValueError("number_of_free_interpolation_nodes must be positive")
    return result


def _coerce_fixed_point_matrices(
    locations: object | None,
    values: object | None,
    n_dimension: int,
) -> tuple[tuple[FloatArray, FloatArray], ...]:
    """Convert optional fixed-point matrices to one location/value pair per variable."""
    if locations is None or np.asarray(locations).size == 0:
        if values is not None and np.asarray(values).size:
            raise ValueError("fixed_point_values require fixed_point_locations")
        return tuple(
            (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
            for _ in range(n_dimension)
        )
    location_array = as_float_array(locations, name="fixed_point_locations")
    value_array = as_float_array(values, name="fixed_point_values")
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
