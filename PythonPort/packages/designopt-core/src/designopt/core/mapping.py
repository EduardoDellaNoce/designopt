"""Map design samples to system measures through mapping objects that can be combined.

Mappings can call functions, use predictive models, restore fixed variables, or build functional
design variables. Each result keeps one response row per design. Combining mappings applies
design transformations before system evaluation. Each transformation preserves the
design/response row pairing.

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
from designopt.core.configuration import clone_configuration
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
    """Create a constant interpolator for one support point or a shape-preserving interpolator for
    multiple points.

    If there is one support point, return a constant function. For two or more points, pass the
    points and ``options`` to :class:`scipy.interpolate.PchipInterpolator`. This piecewise cubic
    Hermite interpolating polynomial (PCHIP) preserves the local data shape.

    Estimating values between known support locations is interpolation. The returned object
    accepts parentheses calls, so it is callable. Constructing such an object makes this
    function an interpolator factory.
    """

    if x.size == 1:
        constant = float(y[0])

        def evaluate(query: object) -> FloatArray:
            """Repeat the constant support value with the same shape as the query.

            Parameters
            ----------
            query : array_like
                Coordinates whose shape determines the output shape; their values do not
                affect a single-point interpolant.

            Returns
            -------
            numpy.ndarray
                Floating-point array filled with the sole support value and shaped like
                ``query``.
            """
            query_array = as_float_array(query, name="interpolation query")
            return np.full(query_array.shape, constant, dtype=np.float64)

        return evaluate
    return cast(Interpolator, PchipInterpolator(x, y, **options))


@dataclass(frozen=True, slots=True, eq=False)
class MappingResult(ImmutableArrayRecord):
    """Store system measures and optional metadata returned for a design batch.

    A channel is a separate output group: performance or physical feasibility. Each supplied
    group has one row per design, including groups with no columns. An absent group is ``None``;
    an empty matrix still declares its row and column dimensions.

    Parameters
    ----------
    performance : array_like or None
        Real performance matrix without NaN, with one design per row. Signed infinities
        retain explicit neutral or rejected-model response signals.
    physical_feasibility : array_like or None, optional
        Real feasibility matrix without NaN, with one design per row with the same number of rows as
        ``performance`` when both are present.
    metadata : object, optional
        Additional model information retained for later functions. The record does not copy
        this object.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None = None
    metadata: MappingMetadata | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate measure matrices and require a common sample count."""
        row_count: int | None = None
        for name in ("performance", "physical_feasibility"):
            value = getattr(self, name)
            if value is None:
                continue
            array = as_samples(value, name=name, finite=False)
            if np.any(np.isnan(array)):
                raise ValueError(f"{name} must not contain NaN")
            if row_count is not None and array.shape[0] != row_count:
                raise ValueError("mapping result arrays must have equal row counts")
            row_count = array.shape[0]
            object.__setattr__(self, name, array)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def performance_measure(self) -> FloatArray | None:
        """Return the performance output group through its older property name.

        Returns
        -------
        numpy.ndarray or None
            Performance matrix with one design per row, or ``None`` when that output group
            was not produced.
        """

        return self.performance

    @property
    def physical_feasibility_measure(self) -> FloatArray | None:
        """Return the physical-feasibility output group through its older property name.

        Returns
        -------
        numpy.ndarray or None
            Physical-feasibility matrix with one design per row, or ``None`` when that
            output group was not produced.
        """

        return self.physical_feasibility


class BottomUpMapping(Protocol):
    """Define the response method required to map numeric design samples to system measures.

    This Python protocol specifies method and result requirements. Independent classes can
    satisfy it by providing ``response`` without inheriting from this protocol.
    Matching those capabilities is structural typing.
    """

    def response(self, design_sample: FloatArray, /) -> MappingResult:
        """Evaluate a design matrix with one design per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix passed by position, rather than by keyword name, with shape
            ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Performance and optional feasibility measures for every row.
        """


@dataclass(frozen=True, slots=True, eq=False)
class CallableMappingOutput(ImmutableArrayRecord):
    """Store auxiliary outputs from separate system and physical-feasibility calls.

    Parameters
    ----------
    system_output, physical_feasibility_output : object or None
        Caller-owned auxiliary values returned by the corresponding supplied function. The
        record does not inspect or copy them. Equality requires the same Python object for
        each value.
    """

    system_output: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_output: object | None = field(metadata={"immutable": "opaque"})


@dataclass(slots=True)
class CallableMapping:
    """Call Python functions through the :class:`BottomUpMapping` response interface.

    Explicit parameter modes determine how configuration reaches each supplied function.
    Defaults supply measures when an output group has no supplied function.

    A supplied function invoked by the mapping is a callback. It receives the complete sample
    matrix in one call, called vectorized evaluation. Its response must preserve the input row
    pairing.

    Parameters
    ----------
    system_function : callable
        Function or callable object called once with the full design matrix. A callable
        object defines Python behavior for a call with parentheses.
    parameters : object, optional
        Parameter values passed according to ``parameter_mode``.
    parameter_mode : {"omit", "single", "expand"}, default="omit"
        Omit parameters, pass them as one positional object, or expand a sequence into
        positional arguments or a dictionary-like mapping into keyword arguments.
    feasibility_function : callable, optional
        Separate supplied function used only when ``system_function`` does not return a
        feasibility measure.
    default_feasibility : array_like, optional
        Row repeated for each sample when no supplied feasibility function or system
        feasibility result is available.
    feasibility_parameters : object, optional
        Parameter values for ``feasibility_function``. ``None`` reuses ``parameters``.
    feasibility_parameter_mode : {"omit", "single", "expand"}, optional
        Feasibility call mode. ``None`` reuses ``parameter_mode``.

    Notes
    -----
    A supplied system function may return a performance array, ``(performance, feasibility)``,
    ``(performance, feasibility, metadata)``, or a :class:`MappingResult`.
    """

    system_function: SystemFunction
    parameters: object = None
    parameter_mode: str = "omit"
    feasibility_function: SystemFunction | None = None
    default_feasibility: object | None = None
    feasibility_parameters: object | None = None
    feasibility_parameter_mode: str | None = None

    def __post_init__(self) -> None:
        """During construction, validate supplied functions and their parameter modes."""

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

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare callback inputs separately from evaluation runtime state.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            Callback settings and completeness for this exact adapter class. Subclasses
            must override this declaration to identify additional result-affecting inputs.

        Notes
        -----
        Nested callbacks can still have unverifiable hidden state. A complete declaration
        identifies model inputs without treating evaluation counters or caches as inputs.
        """
        return {
            "system_function": self.system_function,
            "parameters": self.parameters,
            "parameter_mode": self.parameter_mode,
            "feasibility_function": self.feasibility_function,
            "default_feasibility": self.default_feasibility,
            "feasibility_parameters": self.feasibility_parameters,
            "feasibility_parameter_mode": self.feasibility_parameter_mode,
        }, type(self) is CallableMapping

    def clone_configuration(self) -> CallableMapping:
        """Copy base adapter inputs or preserve an undeclared subclass reference.

        Returns
        -------
        CallableMapping
            Independent base adapter or original subclass. Nested declared collaborators
            use their clone methods; unsupported collaborators remain borrowed.

        Notes
        -----
        A subclass can change response behavior. Keeping its reference preserves that
        behavior until it provides its own configuration clone.
        """
        if type(self) is not CallableMapping:
            return self
        return CallableMapping(
            clone_configuration(self.system_function),
            parameters=clone_configuration(self.parameters),
            parameter_mode=self.parameter_mode,
            feasibility_function=clone_configuration(self.feasibility_function),
            default_feasibility=clone_configuration(self.default_feasibility),
            feasibility_parameters=clone_configuration(self.feasibility_parameters),
            feasibility_parameter_mode=self.feasibility_parameter_mode,
        )

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Evaluate the configured system and supplied feasibility functions for each design batch.

        The configured functions are callbacks: this method invokes them for the caller. Each
        callback receives the complete design matrix in one call, called vectorized evaluation.

        Parameters
        ----------
        design_sample : array_like
            Finite design matrix with shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Real measure rows without NaN, plus auxiliary supplied function outputs.
            Signed infinities remain engineering response signals. Absent groups remain None.

        Raises
        ------
        ValueError
            If a measure is nonreal, contains NaN, or lacks one row per sample.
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
        """Bind this mapping's parameters and call mode to the shared callback policy.

        Parameters
        ----------
        function : callable
            Supplied system callback.
        samples : numpy.ndarray
            Validated design matrix with one sample per row.

        Returns
        -------
        object
            Raw callback result. Response validation occurs in :meth:`response`.

        Notes
        -----
        The instance method binds the configured parameter state. The shared calling policy
        applies omission, one-argument passing, or positional/keyword expansion.
        """
        return _invoke_with_parameters(function, samples, self.parameters, self.parameter_mode)

    def _invoke_feasibility(self, function: SystemFunction, samples: FloatArray) -> object:
        """Call the supplied feasibility function with its explicit options or inherited system
        options.
        """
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
    """Convert a supplied function result to :class:`MappingResult`.

    Accept an existing record, a measure array, or a tuple containing two or three values. Tuple
    positions hold performance, feasibility, and optional metadata. Require one row per design
    in every supplied measure group, including zero-column groups. This keeps response rows
    paired with the input designs.

    Converting supported input representations to a required result type is coercion. Here
    coercion also checks shapes so every output row still describes its original design.
    """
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
    """Separate a supplied feasibility function result into measures and auxiliary output.

    A two-entry tuple contains the measure array followed by additional model information. A
    single array has no additional information. Validate one real measure row without NaN
    per design.
    """
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("a feasibility function tuple must contain measure and output")
        return _coerce_measure(value[0], n_sample, "physical_feasibility"), value[1]
    return _coerce_measure(value, n_sample, "physical_feasibility"), None


def _repeat_default(
    value: object | None, n_sample: int, name: str, *, finite: bool = False
) -> FloatArray | None:
    """Repeat a real default row without NaN. Preserve an absent default as ``None``.

    When finite is true, require finite defaults, as required for surrogate responses.
    Otherwise retain explicit signed-infinity response signals.
    """
    if value is None or np.asarray(value).size == 0:
        return None
    row = as_float_array(value, name=name).reshape(1, -1)
    if np.any(np.isnan(row)):
        raise ValueError(f"{name} must not contain NaN")
    if finite and np.any(~np.isfinite(row)):
        raise ValueError(f"{name} must contain only finite values")
    return np.repeat(row, n_sample, axis=0)


def _invoke_with_parameters(
    function: SystemFunction,
    samples: FloatArray,
    parameters: object,
    parameter_mode: str,
) -> object:
    """Call a supplied function with omitted, single, or expanded parameters according to its
    configured mode.

    Omit parameters, pass them as one object, or expand their contents. Dictionary-like mappings
    supply arguments by keyword name; ordered sequences supply them by position.
    """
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
    """Validate the supplied function parameter mode and return its normalized value.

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
    """Validate a supplied measure output group and preserve its declared empty dimensions."""
    if value is None:
        return None
    return _coerce_measure(value, n_sample, name)


def _coerce_measure(value: object, n_sample: int, name: str, *, finite: bool = False) -> FloatArray:
    """Convert supplied function measures to a real matrix without NaN, with one sample per row.

    Retain signed-infinity response signals unless finite is true. Predictions require finite
    values so an invalid numerical prediction cannot become a model-rejection signal.

    A scalar is valid only for one sample. A vector holds one measure per sample, or multiple
    measures when there is one sample. Validate row counts after reshaping so conversion cannot
    silently change which design a response describes.

    Changing supported scalar, vector, and matrix representations to the required matrix form is
    coercion. Shape validation prevents this coercion from changing sample-to-response pairing.
    """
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
    result = as_samples(array, name=name, finite=finite)
    if np.any(np.isnan(result)):
        raise ValueError(f"{name} must not contain NaN")
    if result.shape[0] != n_sample:
        raise ValueError(f"{name} must contain one row per design sample")
    return result


class Predictor(Protocol):
    """Define the prediction method required by :class:`SurrogateMapping`.

    A predictor estimates measures from designs through ``predict``. This protocol specifies the
    method without requiring models to share a base class. Matching those capabilities is
    structural typing.
    """

    def predict(self, design_sample: FloatArray, /) -> object:
        """Predict measures for a design matrix with one sample per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Finite design matrix with shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        object
            A measure array, ``(measure, output)`` pair, or prediction object exposing its
            measure array through a ``mean`` attribute. Here ``mean`` is predicted response
            data, not an averaging method.

        Returns may be a value array, ``(value, output)``, or an object exposing a ``mean``
        attribute.
        """


@dataclass(frozen=True, slots=True, eq=False)
class SurrogateMappingOutput(ImmutableArrayRecord):
    """Store auxiliary prediction results from performance and physical-feasibility models.

    Parameters
    ----------
    performance_output, physical_feasibility_output : object or None
        Caller-owned model results stored alongside their converted mean arrays. The record
        does not inspect or copy them. Each result compares by identity.
    """

    performance_output: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_output: object | None = field(metadata={"immutable": "opaque"})


@dataclass(slots=True)
class SurrogateMapping:
    """Predict system measures using separate performance and physical-feasibility models.

    A missing model uses its configured default. Prediction means become measure matrices. A
    surrogate estimates system responses instead of evaluating the original system calculation.
    Each matrix preserves one response row per design.

    Parameters
    ----------
    performance_model, feasibility_model : predictor or callable, optional
        Model exposing ``predict(samples)`` or function/object called with ``samples``.
    default_performance, default_feasibility : array_like, optional
        Rows repeated across samples when the corresponding model is absent.
    """

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    feasibility_model: Predictor | Callable[[FloatArray], object] | None = None
    default_performance: object | None = None
    default_feasibility: object | None = None

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Return predicted or default performance and feasibility measures for each design sample.

        Parameters
        ----------
        design_sample : array_like
            Design matrix of shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Finite predicted or default measures plus original model outputs as metadata.
            An absent model with an absent default leaves its measure group unavailable.

        Raises
        ------
        ValueError
            If prediction values are nonreal or nonfinite, or row counts differ from samples.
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
        """Return finite model predictions, or repeat a configured default when the model is absent.

        Parameters
        ----------
        model : predictor, callable, or None
            Model called with ``samples``, or through ``predict(samples)``. Tuple results
            contain value and metadata. A noncallable ``mean`` field supplies prediction data.
        default : array_like or None
            Finite values repeated per sample, or no measure group when absent or empty.
        samples : numpy.ndarray
            Validated design matrix with one sample per row.
        name : str
            Measure-group name used in validation errors.

        Returns
        -------
        measure : numpy.ndarray or None
            Finite response matrix with one row per design. An absent model and default
            produce no measure matrix.
        metadata : object
            Original model output, or None when no model is configured.

        Raises
        ------
        ValueError
            If a prediction tuple has the wrong length or numeric values/rows are invalid.

        Notes
        -----
        Inspect a prediction's ``mean`` data field without invoking numeric ``mean`` methods.
        This distinguishes a structured prediction result from an ordinary NumPy value.
        """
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
            return _coerce_measure(
                prediction, samples.shape[0], name, finite=True
            ), prediction_output
        return _repeat_default(default, samples.shape[0], f"default_{name}", finite=True), None


@dataclass(frozen=True, slots=True, eq=False)
class FixedVariableDesignData(ImmutableArrayRecord):
    """Store bounds, starting values, and components after removing fixed design variables.

    Store optional reduced lower and upper bounds and an optional reduced initial design.
    Component vectors start at index zero for the first variable. Remove fixed entries and
    renumber the remaining indices.
    """

    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: tuple[IntArray, ...]


@dataclass(slots=True)
class FixedVariableMapping:
    """Expose free design variables and restore fixed values before calling the underlying mapping.

    The full design preserves original column positions while callers supply only the free
    columns.

    Parameters
    ----------
    mapping : BottomUpMapping
        Underlying mapping that accepts the complete design vector.
    n_dimension : int
        Number of variables in that complete design vector.
    fixed_indices : array_like of int
        Unique column indices starting at zero for the first variable to reconstruct with
        fixed values.
    fixed_values : array_like
        One finite value per fixed index.
    """

    mapping: BottomUpMapping
    n_dimension: int
    fixed_indices: object
    fixed_values: object

    def __post_init__(self) -> None:
        """Validate the full design width and the fixed-variable indices and values."""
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
        """Return the sorted indices starting at zero of the free design variables.

        Returns
        -------
        numpy.ndarray
            One-dimensional integer array containing every non-fixed index in ascending
            order.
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
        """Insert fixed values into the free-variable samples to reconstruct complete designs.

        Parameters
        ----------
        design_sample : array_like
            Free-variable matrix with one design per row.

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
        """Restore fixed columns, then pass the complete designs to the underlying mapping.

        Parameters
        ----------
        design_sample : array_like
            Matrix containing only free-variable columns, with one design per row.

        Returns
        -------
        MappingResult
            Result returned by the underlying mapping after fixed columns have been
            reconstructed.
        """
        expanded = self.expand(design_sample)
        return _coerce_mapping_result(self.mapping.response(expanded), expanded.shape[0])

    def reduce_bounds(self, lower: object, upper: object) -> tuple[FloatArray, FloatArray]:
        """Remove fixed-variable columns from the full-design bounds.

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
        """Construct a fixed-variable mapping using a Boolean mask and the corresponding fixed
        values.

        Parameters
        ----------
        mapping : BottomUpMapping
            Mapping that consumes full design vectors.
        is_fixed_variable : array_like of bool
            Nonempty one-dimensional mask; true entries identify fixed variables and its
            length defines the full design dimension.
        fixed_values : array_like
            One finite value for each true mask entry, in mask order.

        Returns
        -------
        FixedVariableMapping
            Mapping configured with fixed indices starting at zero derived from the mask.

        ``True`` entries identify fixed variables and the mask length defines the full design
        dimension.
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
        """Remove fixed variables from bounds, starting values, and component indices.

        Parameters
        ----------
        lower_bound, upper_bound, initial_design : array_like, optional
            Full-length vectors to reduce. ``None`` or an empty value remains absent.
        component_indices : sequence of array_like, optional
            Groups of full-design indices starting at zero for the first variable.

        Returns
        -------
        FixedVariableDesignData
            Reduced vectors and component groups. Empty groups are preserved.
        """

        def reduced(value: object | None, name: str) -> FloatArray | None:
            """If a full-design vector is supplied, retain only its free-variable entries.

            Parameters
            ----------
            value : array_like or None
                Full-design vector to subset. ``None`` and empty arrays denote unavailable
                data and remain absent.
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
    """Validate integer indices starting at zero before conversion discards fractional parts."""

    array = as_integer_array(value, name=name, minimum=0)
    if array.ndim > 1:
        raise ValueError(f"{name} must contain finite integer indices")
    return array.reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousMappingSetup(ImmutableArrayRecord):
    """Store a functional-variable mapping and design data expanded over its free interpolation
    nodes.

    Parameters
    ----------
    mapping : ContinuousVariableMapping
        Constructed mapping from discrete values to functions that evaluate each design
        curve.
    functional_bounds : numpy.ndarray
        Expanded lower/upper value bounds with shape ``(2, mapping.n_discrete_values)``.
    initial_design : numpy.ndarray
        Initial functional values repeated at the free interpolation nodes.
    component_indices : tuple of numpy.ndarray
        Component groups expanded into node-value indices starting at zero for the first
        value.
    """

    mapping: ContinuousVariableMapping = field(metadata={"immutable": "opaque"})
    functional_bounds: FloatArray
    initial_design: FloatArray
    component_indices: tuple[IntArray, ...]


class FunctionalDesignMapping(Protocol):
    """Define the response method for designs represented by tuples of interpolation functions.

    A tuple is an ordered collection whose entries cannot be reassigned. This protocol requires
    one result row per tuple of functions, without a shared base class. Matching those
    capabilities is structural typing.
    """

    def response(self, design_sample: FunctionalDesignBatch, /) -> MappingResult:
        """Evaluate functional designs, each represented by a tuple of interpolation functions.

        Parameters
        ----------
        design_sample : sequence of tuples of callables
            Batch passed by position, rather than by keyword name. Each tuple contains one
            real-valued interpolation function per functional variable.

        Returns
        -------
        MappingResult
            One measure row per functional design in each supplied output group.
        """


@dataclass(slots=True)
class ContinuousVariableMapping:
    """Convert nodal design values into interpolation functions, then evaluate the system mapping.

    Nodes are the locations where design values define an interpolation curve. Fixed support
    points and free values define each curve. Coincident fixed points replace free nodes,
    avoiding duplicate independently adjustable values.

    Estimating values between support locations is interpolation. Evaluating beyond the outer
    support locations is extrapolation, enabled by default for the PCHIP interpolator. A
    function that constructs each interpolator is a factory.

    Parameters
    ----------
    system_function : FunctionalDesignMapping or callable
        Function or object with ``response`` that accepts one tuple of interpolation
        functions per design sample.
    parameter_points : tuple of array_like
        Strictly increasing free interpolation locations for each functional variable. Fixed
        constraints replace coincident free locations.
    fixed_points : tuple of ``(locations, values)``, optional
        Fixed interpolation constraints for each functional variable.
    interpolator_factory : callable, optional
        Function that constructs an interpolator as ``factory(x, y,
        **interpolation_options)``.
    interpolation_options : mapping, optional
        Dictionary-like keyword/value options for the function that constructs each
        interpolator. Piecewise cubic Hermite interpolating polynomial (PCHIP) extrapolation
        is enabled by default.
    """

    system_function: FunctionalDesignMapping | Callable[[FunctionalDesignBatch], object]
    parameter_points: tuple[FloatArray, ...]
    fixed_points: tuple[tuple[FloatArray, FloatArray], ...] | None = None
    interpolator_factory: InterpolatorFactory = _default_interpolator_factory
    interpolation_options: Mapping[str, object] = field(
        default_factory=lambda: {"extrapolate": True}
    )

    def __post_init__(self) -> None:
        """Validate interpolation grids, fixed support points, and interpolation options."""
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
        """Count the free nodal values exposed to callers.

        Returns
        -------
        int
            Sum of the free parameter-point counts for all functional variables.
        """

        return sum(points.size for points in self.parameter_points)

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Build one interpolation function per variable, then evaluate the functional system
        mapping.

        Parameters
        ----------
        design_sample : array_like
            Finite matrix with one row per functional design and :attr:`n_discrete_values`
            columns.

        Returns
        -------
        MappingResult
            System measures for the generated tuple of interpolation functions, with one
            output row per input design.

        Each input row is partitioned according to ``parameter_points``. Fixed and free points
        are sorted by location before the interpolator is built. Stable sorting keeps input
        order for equal sorting values.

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
        """Construct a functional-variable mapping and expand design data over its interpolation
        nodes.

        Parameters
        ----------
        system_function : FunctionalDesignMapping or callable
            Evaluate a batch of functional designs. Each design is a tuple containing one
            generated interpolation function per functional variable. Return one measure
            row per design in each supplied output group, as described by
            :class:`FunctionalDesignMapping`.
        base_variable_bounds : array_like
            Finite, strictly ordered location bounds of shape ``(2,
            n_functional_variables)``.
        functional_bounds : array_like
            Lower/upper value bounds with the same shape.
        initial_design : array_like
            One initial value per functional variable.
        component_indices : sequence of array_like, optional
            Functional-variable groups with indices starting at zero to expand over
            interpolation nodes.
        number_of_free_interpolation_nodes : int or sequence of int, default=1
            Positive grid-node count per functional variable before fixed-node replacement.
            A count of one places the sole node at the midpoint.
        number_of_stencils : int or sequence of int, optional
            Compatibility alias for ``number_of_free_interpolation_nodes``.
        fixed_point_locations, fixed_point_values : array_like, optional
            Equal row-by-variable matrices. NaN locations mark absent fixed points; values
            at present locations must be finite.
        interpolator_factory, interpolation_options : optional
            Interpolator construction function and its keyword/value arguments.
        resource_policy : ResourceBudgetPolicy, optional
            Bounds interpolation nodes and transformed design arrays before constructing any
            grid. The estimate excludes hidden interpolation workspace.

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
    """Wrap an interpolator and convert each query result to a floating-point array.

    A wrapper that changes a callable's input or result convention is an adapter. A callable
    supports a parentheses call. This adapter converts the interpolator's results to the array
    representation required by downstream mappings.
    """

    def evaluate(query: object) -> FloatArray:
        """Evaluate one interpolation query and convert its result to a floating-point array.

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
    """Require a nonempty numeric matrix with lower and upper bound rows."""
    array = as_float_array(value, name=name)
    if array.ndim != 2 or array.shape[0] != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (2, n_variables)")
    return array


def _coerce_free_interpolation_node_count(
    value: int | Sequence[int],
    n_dimension: int,
) -> IntArray:
    """Validate positive node counts and expand a scalar count to every functional variable."""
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
    """Select the present fixed interpolation constraints for each functional variable.

    Parameters
    ----------
    locations, values : array_like or None
        Equal row-by-variable matrices. NaN locations mark absent constraints. Values at
        present locations must be finite. Both inputs can be absent or empty.
    n_dimension : int
        Required variable-column count.

    Returns
    -------
    tuple of pairs of numpy.ndarray
        Location and value vectors per variable. Absent constraints produce empty pairs.

    Raises
    ------
    ValueError
        If values lack locations, shapes differ, or a present constraint has nonfinite values.

    Notes
    -----
    Filtering each column by its location marker preserves different fixed-point counts
    across variables. The caller later validates support uniqueness and sorts each curve.
    """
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
