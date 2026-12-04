# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Map design samples to system measures through mapping objects that can be combined.

Mappings can call functions, use predictive models, restore fixed variables, or build functional
design variables. Each result keeps one response row per design. Combining mappings applies
design transformations before system evaluation. Each transformation preserves the
design/response row pairing. ``coerce_mapping_result`` converts every mapping result with one
contract, which all DesignOptPy packages share.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
    as_output_group,
    as_samples,
    as_vector,
    read_only_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.configuration import clone_configuration
from designoptpy.core.geometry.box import Box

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
    """Create a constant interpolator for one support point or a PCHIP interpolator for more.

    Estimating values between known support locations is interpolation. The returned object
    accepts parentheses calls, so it is callable. Constructing such an object makes this
    function an interpolator factory.

    Parameters
    ----------
    x : numpy.ndarray
        Strictly increasing finite support locations, at least one.
    y : numpy.ndarray
        Finite support values, one per location.
    **options : object
        Keyword options for :class:`scipy.interpolate.PchipInterpolator`, such as
        ``extrapolate``. A single support point ignores them.

    Returns
    -------
    callable
        Function of a query array. One support point gives ``y[0]`` at every query location.
        Two or more points give the PCHIP curve through the supports.

    Notes
    -----
    A piecewise cubic Hermite interpolating polynomial (PCHIP) fits one cubic per interval and
    chooses the slopes so that the curve does not overshoot monotonic data. It therefore
    preserves the local data shape. One point defines no slope, so a constant is the only
    curve that the data determines.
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
    # SciPy interpolation loads only for this default; it is slow to import.
    from scipy.interpolate import PchipInterpolator

    return cast(Interpolator, PchipInterpolator(x, y, **options))


@dataclass(frozen=True, slots=True, eq=False)
class MappingResult(ImmutableArrayRecord):
    """Store system measures and optional metadata returned for a design batch.

    Performance and physical feasibility each have their own matrix. Each supplied
    matrix has one row per design, including matrices with no columns. An absent matrix is ``None``;
    an empty matrix still declares its row and column dimensions.

    Parameters
    ----------
    performance : array_like or None
        Real performance matrix without NaN, with one design per row. Signed infinities
        retain explicit neutral or rejected-model response signals.
    physical_feasibility : array_like or None, optional
        Real feasibility matrix without NaN, with one design per row. When both groups are
        present, it has the same row count as ``performance``.
    metadata : object, optional
        Additional model information retained for later functions. The record does not copy
        this object.

    Raises
    ------
    ValueError
        If a supplied group is not a real two-dimensional matrix, contains NaN, or has a row
        count that differs from the other group.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None = None
    metadata: MappingMetadata | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate optional measure matrices and store independent snapshots.

        No input arguments. The method reads ``performance``, ``physical_feasibility``, and
        opaque ``metadata`` from this record.

        Returns
        -------
        None
            The method keeps absent groups as ``None`` and stores supplied groups as read-only
            real matrices with a shared sample count. Invalid ranks, NaN, or unequal row counts
            raise ``ValueError``. Metadata remains the original object.

        Notes
        -----
        A zero-column matrix still declares its row count. Signed infinities remain explicit
        response signals, so finiteness is not required. Copies isolate stored measures from
        later input writes.
        """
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


class BottomUpMapping(Protocol):
    """Define the response method required to map numeric design samples to system measures.

    This Python protocol specifies method and result requirements. Independent classes can
    satisfy it by providing ``response`` without inheriting from this protocol.
    Matching those capabilities is structural typing.
    """

    def response(self, design_sample: FloatArray, /) -> MappingResponse:
        """Evaluate a design matrix with one design per row.

        Parameters
        ----------
        design_sample : numpy.ndarray
            Design matrix passed by position, rather than by keyword name, with shape
            ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResponse
            Performance and optional feasibility measures for every row, as a
            :class:`MappingResult`, a ``(performance[, physical_feasibility[, metadata]])``
            tuple, or a bare performance array. Consumers convert the result with
            :func:`coerce_mapping_result`.
        """


@dataclass(frozen=True, slots=True, eq=False)
class CallableMappingMetadata(ImmutableArrayRecord):
    """Store auxiliary outputs from separate system and physical feasibility calls.

    Parameters
    ----------
    system_function_metadata, physical_feasibility_function_metadata : object or None
        Caller-owned auxiliary values returned by the corresponding supplied function. The
        record does not inspect or copy them. Equality requires the same Python object for
        each value.
    """

    system_function_metadata: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_function_metadata: object | None = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True)
class CallableMapping:
    """Call Python functions through the :class:`BottomUpMapping` response interface.

    Explicit parameter modes determine how configuration reaches each supplied function.
    Defaults supply measures when an output has no supplied function.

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
        positional arguments or a dictionary-like mapping into keyword arguments. The mode
        follows the choice-name rule of :mod:`designoptpy.core.choices` and is stored in its
        canonical spelling.
    feasibility_function : callable, optional
        Separate supplied function used only when ``system_function`` does not return a
        feasibility measure.
    default_feasibility : array_like, optional
        Row repeated for each sample when no supplied feasibility function or system
        feasibility result is available.
    feasibility_parameters : object, optional
        Parameter values for ``feasibility_function``. ``None`` reuses ``parameters``.
    feasibility_parameter_mode : {"omit", "single", "expand"}, optional
        Feasibility call mode, stored in lower case. ``None`` reuses ``parameter_mode``.

    Raises
    ------
    TypeError
        If a supplied function is not callable or a parameter mode is not text.
    ValueError
        If a parameter mode is not ``"omit"``, ``"single"``, or ``"expand"``.

    Notes
    -----
    A supplied system function returns one of the forms that :func:`coerce_mapping_result`
    accepts: a :class:`MappingResult`, a ``(performance[, feasibility[, metadata]])`` tuple, or a
    performance array.

    The mapping is frozen: assigning a field after construction raises
    ``dataclasses.FrozenInstanceError``. The construction checks therefore hold for every
    call, and :meth:`response` does not repeat them. The mapping does not copy ``parameters``
    or the other values; a caller that changes a mutable parameter object changes later
    responses.
    """

    system_function: SystemFunction
    parameters: object = None
    parameter_mode: str = "omit"
    feasibility_function: SystemFunction | None = None
    default_feasibility: ArrayLike | None = None
    feasibility_parameters: object | None = None
    feasibility_parameter_mode: str | None = None

    def __post_init__(self) -> None:
        """Validate callbacks and normalize parameter-mode names.

        No input arguments. The method reads ``system_function``, optional
        ``feasibility_function``, ``parameter_mode``, and optional
        ``feasibility_parameter_mode`` from this mapping.

        Returns
        -------
        None
            The method stores accepted modes in lower case. Noncallable functions or nontext
            modes raise ``TypeError``. Unknown modes raise ``ValueError``.

        Notes
        -----
        Modes select omitted, single-object, or expanded parameter passing. ``None`` keeps the
        feasibility mode inherited from the system mode. Parameters and callbacks remain
        borrowed. This method does not evaluate a model or validate its returned measures.
        """

        if not callable(self.system_function):
            raise TypeError("system_function must be callable")
        if self.feasibility_function is not None and not callable(self.feasibility_function):
            raise TypeError("feasibility_function must be callable when supplied")
        object.__setattr__(
            self, "parameter_mode", _validate_parameter_mode(self.parameter_mode, "parameter_mode")
        )
        if self.feasibility_parameter_mode is not None:
            object.__setattr__(
                self,
                "feasibility_parameter_mode",
                _validate_parameter_mode(
                    self.feasibility_parameter_mode, "feasibility_parameter_mode"
                ),
            )

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare callback inputs separately from evaluation runtime state.

        No input arguments.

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

        No input arguments.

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
            Real measure rows without NaN. Signed infinities remain engineering response
            signals. Absent groups remain None. The metadata is the metadata of the converted
            system result: the third tuple entry or the record's metadata, or None for a bare
            array. When the separate feasibility function runs, the metadata is a
            :class:`CallableMappingMetadata`. It holds this system metadata and the auxiliary
            output of the feasibility function, or None when that function returns a bare
            array. When the system function supplies the feasibility group, or no feasibility
            source is configured, the converted system result is returned unchanged.

        Raises
        ------
        TypeError
            If the system function returns an unsupported result type.
        ValueError
            If a measure is nonreal, contains NaN, or lacks one row per sample.
        """
        samples = as_samples(design_sample)
        system_value = _invoke_with_parameters(
            self.system_function, samples, self.parameters, self.parameter_mode
        )
        result = coerce_mapping_result(system_value, samples.shape[0])
        if result.physical_feasibility is not None:
            return result
        if self.feasibility_function is None:
            feasibility = _repeat_default(
                self.default_feasibility,
                samples.shape[0],
                "default_feasibility",
            )
            if feasibility is None:
                return result
            return MappingResult(result.performance, feasibility, result.metadata)
        feasibility_value = self._invoke_feasibility(self.feasibility_function, samples)
        feasibility, physical_feasibility_prediction_metadata = _coerce_feasibility_result(
            feasibility_value,
            samples.shape[0],
        )
        return MappingResult(
            result.performance,
            feasibility,
            CallableMappingMetadata(result.metadata, physical_feasibility_prediction_metadata),
        )

    def _invoke_feasibility(self, function: SystemFunction, samples: FloatArray) -> object:
        """Call the feasibility function with its own parameters or the system parameters.

        Parameters
        ----------
        function : callable
            The configured feasibility function.
        samples : numpy.ndarray
            Validated design matrix with one sample per row.

        Returns
        -------
        object
            Raw feasibility result, converted later by :func:`_coerce_feasibility_result`.

        Notes
        -----
        ``feasibility_parameters`` and ``feasibility_parameter_mode`` apply when they are
        set. Each value that is None reuses the matching system setting.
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


# Return forms of a mapping function or a ``response`` method: a MappingResult, a tuple
# ``(performance[, physical_feasibility[, metadata]])`` whose None entries mark absent groups,
# or a bare performance array. ``coerce_mapping_result`` converts each form to a MappingResult.
type MappingResponse = (
    MappingResult
    | tuple[ArrayLike | None]
    | tuple[ArrayLike | None, ArrayLike | None]
    | tuple[ArrayLike | None, ArrayLike | None, MappingMetadata]
    | ArrayLike
)


def coerce_mapping_result(value: object, n_sample: int, *, finite: bool = False) -> MappingResult:
    """Convert a mapping response to a :class:`MappingResult` with one row per design.

    A mapping function and a ``response`` method can return the same three forms:

    - a :class:`MappingResult`, returned unchanged after the row and finiteness checks;
    - a tuple ``(performance[, physical_feasibility[, metadata]])`` with one to three entries;
    - a bare array, which is the performance group alone.

    ``None`` marks an absent output and stays ``None``. Every supplied group follows the
    shape rule of :func:`~designoptpy.core.arrays.as_output_group`. For example, an empty vector,
    such as ``[]``, becomes an ``(n_sample, 0)`` matrix: the group has no columns.
    :func:`~designoptpy.core.evaluation.coerce_evaluation` applies the same rule to deficits.

    Parameters
    ----------
    value : object
        Result of a mapping function or of a ``response`` method.
    n_sample : int
        Number of designs in the request. Every supplied group must have this row count.
    finite : bool, default=False
        Reject infinite values. Surrogate regression training and surrogate predictions use
        ``True``. With ``False``, signed infinities stay as engineering response signals.

    Returns
    -------
    MappingResult
        Real measure matrices without NaN, one row per design, and the returned metadata.

    Raises
    ------
    TypeError
        If ``value`` is an object that is not array data, such as a
        :class:`~designoptpy.core.evaluation.DesignEvaluation`.
    ValueError
        If a tuple has another length, or a group has the wrong shape, contains NaN, or,
        with ``finite=True``, contains infinity.

    Notes
    -----
    Converting supported result forms to one required type is coercion. The shape checks keep
    each response row paired with the design that produced it. A bare array is the performance
    group, because a mapping always has that group first. A deficit record is rejected because
    deficits are not raw measures.
    """
    if isinstance(value, MappingResult):
        for name, array in (
            ("performance", value.performance),
            ("physical_feasibility", value.physical_feasibility),
        ):
            if array is None:
                continue
            if array.shape[0] != n_sample:
                raise ValueError(f"{name} must contain one row per design sample")
            if finite and not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain only finite values")
        return value
    if isinstance(value, tuple):
        if not 1 <= len(value) <= 3:
            raise ValueError("a mapping result tuple must contain one, two, or three values")
        performance = value[0]
        physical = value[1] if len(value) > 1 else None
        metadata = value[2] if len(value) > 2 else None
    else:
        performance = np.asarray(value)
        if performance.ndim == 0 and performance.dtype == object:
            raise TypeError(
                "a mapping result must be a MappingResult, a (performance[, physical_feasibility"
                f"[, metadata]]) tuple, or a performance array; got {type(value).__name__}"
            )
        physical, metadata = None, None
    return MappingResult(
        None
        if performance is None
        else as_output_group(performance, n_sample, name="performance", finite=finite),
        None
        if physical is None
        else as_output_group(physical, n_sample, name="physical_feasibility", finite=finite),
        metadata,
    )


def _coerce_feasibility_result(
    value: object,
    n_sample: int,
) -> tuple[FloatArray, object | None]:
    """Separate a supplied feasibility function result into measures and auxiliary output.

    Parameters
    ----------
    value : array_like or tuple
        A measure array, or a two-entry tuple ``(measure, output)``.
    n_sample : int
        Number of designs in the request.

    Returns
    -------
    measure : numpy.ndarray
        Real feasibility matrix without NaN, with ``n_sample`` rows. Signed infinities stay.
    output : object or None
        The second tuple entry, or None for a bare array.

    Raises
    ------
    ValueError
        If a tuple has another length, or the measure has the wrong shape or contains NaN.

    Notes
    -----
    The measure follows the shape rule of :func:`~designoptpy.core.arrays.as_output_group`.
    """
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("a feasibility function tuple must contain measure and output")
        return as_output_group(value[0], n_sample, name="physical_feasibility"), value[1]
    return as_output_group(value, n_sample, name="physical_feasibility"), None


def _repeat_default(
    value: ArrayLike | None, n_sample: int, name: str, *, finite: bool = False
) -> FloatArray | None:
    """Repeat a real default row without NaN. An absent default stays ``None``.

    Parameters
    ----------
    value : array_like or None
        Default measure values for one design. None or an empty value means no default.
    n_sample : int
        Number of rows to produce.
    name : str
        Argument name used in errors.
    finite : bool, default=False
        Require finite defaults, as surrogate responses do. Otherwise retain explicit
        signed-infinity response signals.

    Returns
    -------
    numpy.ndarray or None
        Matrix of shape ``(n_sample, n_columns)`` whose rows all equal the flattened default,
        or None when no default is given.

    Raises
    ------
    ValueError
        If the default is complex or contains NaN, or contains infinity when ``finite`` is
        true.

    Notes
    -----
    An empty default, such as ``[]``, also returns None. The measure group then stays absent,
    as for a missing default; it does not become a zero-column matrix.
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
    """Call a supplied function with omitted, single, or expanded parameters.

    The configured mode selects the call form. ``"omit"`` passes no parameters, ``"single"``
    passes them as one object, and ``"expand"`` unpacks them. Dictionary-like mappings supply
    arguments by keyword name; ordered sequences supply them by position.

    Parameters
    ----------
    function : callable
        Supplied system or feasibility callback.
    samples : numpy.ndarray
        Validated design matrix with one sample per row.
    parameters : object
        Parameter values for the callback. With ``"expand"``, None passes no parameters.
    parameter_mode : {"omit", "single", "expand"}
        Lower-case mode that :class:`CallableMapping` validated at construction.

    Returns
    -------
    object
        Raw callback result. :meth:`CallableMapping.response` converts and validates it.

    Raises
    ------
    TypeError
        If ``"expand"`` receives parameters that are neither a mapping, a non-string
        sequence, nor None.
    """
    if parameter_mode == "omit":
        return function(samples)
    if parameter_mode == "single":
        return function(samples, parameters)
    # The remaining validated mode is "expand".
    if parameters is None:
        return function(samples)
    if isinstance(parameters, Mapping):
        return function(samples, **dict(parameters))
    if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes, bytearray)):
        return function(samples, *parameters)
    raise TypeError("expanded parameters must be a mapping or non-string sequence")


def _validate_parameter_mode(value: object, name: str) -> str:
    """Validate the supplied function parameter mode and return its normalized value.

    Parameters
    ----------
    value : object
        Candidate mode text, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    name : str
        Argument name used in errors.

    Returns
    -------
    str
        The canonical mode: ``"single"``, ``"expand"``, or ``"omit"``.

    Raises
    ------
    TypeError
        If ``value`` is not text.
    ValueError
        If it is not ``"single"``, ``"expand"``, or ``"omit"``.
    """

    if not isinstance(value, str):
        raise TypeError(f"{name} must be text")
    return parse_choice(value, ("single", "expand", "omit"), name=name)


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
        """


@dataclass(frozen=True, slots=True, eq=False)
class SurrogateMappingMetadata(ImmutableArrayRecord):
    """Store auxiliary prediction results and skipped-prediction masks of a surrogate mapping.

    Parameters
    ----------
    performance_prediction_metadata, physical_feasibility_prediction_metadata : object or None
        Caller-owned model results for the predicted designs only, stored alongside their
        converted mean arrays. ``None`` for an absent model, or when the trusted range of the
        model skipped every design. The record does not inspect or copy them. Each result
        compares by identity.
    performance_prediction_skipped, physical_feasibility_prediction_skipped : BoolArray or None
        One entry per design: true where the design lies outside the trusted range of that
        model, so the model did not predict it. Every entry is false when the model has no
        trusted range. ``None`` for an absent model.
    """

    performance_prediction_metadata: object | None = field(metadata={"immutable": "opaque"})
    physical_feasibility_prediction_metadata: object | None = field(
        metadata={"immutable": "opaque"}
    )
    performance_prediction_skipped: BoolArray | None = None
    physical_feasibility_prediction_skipped: BoolArray | None = None


@dataclass(frozen=True, slots=True)
class SurrogateMapping:
    """Predict system measures using separate performance and physical feasibility models.

    A missing model uses its configured default. Prediction means become measure matrices. A
    surrogate estimates system responses instead of evaluating the original system calculation.
    Each matrix preserves one response row per design. Optionally, each model applies only
    inside a trusted design range. A design outside that range is not predicted. It gets
    ``+inf`` in every measure column of that group, the mapping rejection signal, and a
    skipped-prediction mask marks it.

    Parameters
    ----------
    performance_model, feasibility_model : predictor or callable, optional
        Model exposing ``predict(samples)`` or function/object called with ``samples``.
        With a trusted range, the model can receive a zero-row query. It must then return a
        zero-row measure matrix of its width.
    default_performance, default_feasibility : array_like, optional
        Finite rows repeated across samples when the corresponding model is absent. None or
        an empty value leaves that measure group absent.
    performance_trusted_range, feasibility_trusted_range : array_like or None, optional
        Design box ``[lower; upper]`` of shape ``(2, n_dimensions)`` where each model
        applies. Only designs inside the box, bounds included, reach that model. Infinite
        bounds are allowed; NaN is not. A box with a lower bound above its upper bound, such
        as ``[inf; -inf]``, contains no design. ``None`` (default) predicts every design.
        A range needs the model of its group: a default row has no prediction to restrict.
    performance_measure_index, feasibility_measure_index : array_like or None, optional
        Zero-based prediction columns to keep, in the given order, as a nonempty vector of
        nonnegative integers; a repeated index repeats its column. The mapping validates the
        whole prediction first and then selects; a design outside the trusted range gets
        ``+inf`` in every selected column. ``None`` (default) keeps every column. An index needs
        the model of its group: a default row already describes the selected response, so no
        index applies to it.

    Raises
    ------
    ValueError
        If a trusted range is not a real ``(2, n)`` matrix without NaN, a measure index is not
        a nonempty vector of nonnegative integers or has an entry above the ``int64`` range, or
        a trusted range or a measure index is given without the model of its group. The model
        checks come after the format checks, in this order:
        ``"performance_trusted_range requires a performance model"``,
        ``"feasibility_trusted_range requires a feasibility model"``,
        ``"performance_measure_index requires a performance model"``, and
        ``"feasibility_measure_index requires a feasibility model"``.

    Notes
    -----
    The mapping is frozen: assigning a field after construction raises
    ``dataclasses.FrozenInstanceError``. It does not copy the models or defaults, so a model
    that is refitted in place changes later predictions. Each trusted range and measure index
    is stored as a read-only copy, so the model checks at construction hold for every call.

    Column selection keeps a subset of a model's outputs, for example the measures of one
    requirement set. For the model ``[x0, 2 * x0, 3 * x0 + x1]``, the index ``[2, 0, 0]`` maps the
    design ``[1, 0]`` to ``[3, 1, 1]``.

    A surrogate fitted to observations is supported only near them. The trusted range records
    where the caller accepts that support. A common choice is the bounding box of the
    training rows that meet every requirement::

        deficit, _ = measure_to_deficit(model.measures, lower_limit, upper_limit)
        strict_box, _ = bounding_boxes(model.design_samples, np.all(deficit <= 0.0, axis=1))
        trusted_range = np.vstack((strict_box.lower, strict_box.upper))

    ``measure_to_deficit`` comes from :mod:`designoptpy.core` and ``bounding_boxes`` from
    :mod:`designoptpy.core.geometry`. ``bounding_boxes`` raises ``ValueError`` when no row
    qualifies. Use ``np.vstack((np.full(n, np.inf), np.full(n, -np.inf)))`` to reject every
    design in that case instead. The box is a range heuristic. Good rows at ``x = -1`` and
    ``x = 1`` enclose ``x = 0``, which can still violate a nonlinear requirement, so the box
    does not certify predictions.
    """

    performance_model: Predictor | Callable[[FloatArray], object] | None = None
    feasibility_model: Predictor | Callable[[FloatArray], object] | None = None
    default_performance: ArrayLike | None = None
    default_feasibility: ArrayLike | None = None
    performance_trusted_range: FloatArray | None = None
    feasibility_trusted_range: FloatArray | None = None
    performance_measure_index: IntArray | None = None
    feasibility_measure_index: IntArray | None = None

    def __post_init__(self) -> None:
        """Validate trusted ranges and measure indices and store read-only copies of them.

        No input arguments. The method reads the optional trusted ranges and measure indices,
        and whether each model is present, from this mapping.

        Returns
        -------
        None
            The method stores each supplied range as a real ``(2, n_dimensions)`` matrix
            without NaN and each supplied index as a read-only ``int64`` vector. Absent values
            stay None.

        Raises
        ------
        ValueError
            If a range has an invalid shape or value, an index is empty, not one-dimensional,
            not integer, Boolean, or negative, or a range or an index has no model of its group.

        Notes
        -----
        Rows contain lower and upper bounds. Infinite bounds are allowed. Reversed bounds
        define an empty range. Response-time range checks select which designs reach each
        model; this method does not certify prediction accuracy. An index against the
        prediction width can only be checked at response time, when the model declares its
        width. A range or an index without its model would change nothing, so it is an input
        error: the four model requirements follow the format checks, in the documented order.
        """
        for name in ("performance_trusted_range", "feasibility_trusted_range"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _trusted_range(value, name))
        for name in ("performance_measure_index", "feasibility_measure_index"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _measure_index(value, name))
        requirements = (
            ("performance_trusted_range", self.performance_model, "performance"),
            ("feasibility_trusted_range", self.feasibility_model, "feasibility"),
            ("performance_measure_index", self.performance_model, "performance"),
            ("feasibility_measure_index", self.feasibility_model, "feasibility"),
        )
        for name, model, group in requirements:
            if getattr(self, name) is not None and model is None:
                raise ValueError(f"{name} requires a {group} model")

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Return predicted or default performance and feasibility measures for each design sample.

        For each measure matrix with a model, the mapping runs five steps:

        1. It marks the designs inside the trusted range of the model, or every design without
           a range. This step uses only the design coordinates.
        2. It predicts the marked designs only. When none is marked, it predicts a zero-row
           query, so that the model declares its measure width.
        3. It requires finite real predictions with one row per predicted design.
        4. It keeps the columns of the measure index, in index order, or every column without
           an index.
        5. It gives each design outside the range ``+inf`` in every kept measure column.

        Parameters
        ----------
        design_sample : array_like
            Finite design matrix of shape ``(n_samples, n_dimensions)``.

        Returns
        -------
        MappingResult
            Finite predicted or default measures, with ``+inf`` rows for designs outside a
            trusted range. The metadata is a :class:`SurrogateMappingMetadata` with the model
            outputs and the skipped-prediction masks. An absent model with an absent default
            leaves its measure group unavailable.

        Raises
        ------
        ValueError
            If prediction values are nonreal or nonfinite, or row counts differ from the
            predicted designs. Also if a trusted range does not have one column per design
            variable, or a measure index selects a column at or above the prediction width.

        Notes
        -----
        Deciding applicability before prediction means that a design outside the range never
        reaches the model. Its prediction can fail to exist; for example, a quadratic feature
        of ``1e200`` overflows float64. A model error for a design inside the range is not
        caught. ``+inf`` is the mapping rejection signal: :class:`designoptpy.sso.MappingEvaluator`
        turns it into ``+inf`` deficits, and :class:`designoptpy.sso.MultiFidelityEvaluator` then
        evaluates the design with high fidelity.
        """
        samples = as_samples(design_sample)
        performance, performance_prediction_metadata, performance_skipped = (
            self._prediction_or_default(
                self.performance_model,
                self.default_performance,
                self.performance_trusted_range,
                self.performance_measure_index,
                samples,
                "performance",
                "performance_measure_index",
            )
        )
        feasibility, physical_feasibility_prediction_metadata, feasibility_skipped = (
            self._prediction_or_default(
                self.feasibility_model,
                self.default_feasibility,
                self.feasibility_trusted_range,
                self.feasibility_measure_index,
                samples,
                "physical_feasibility",
                "feasibility_measure_index",
            )
        )
        return MappingResult(
            performance,
            feasibility,
            SurrogateMappingMetadata(
                performance_prediction_metadata,
                physical_feasibility_prediction_metadata,
                performance_skipped,
                feasibility_skipped,
            ),
        )

    @staticmethod
    def _prediction_or_default(
        model: Predictor | Callable[[FloatArray], object] | None,
        default: ArrayLike | None,
        trusted_range: FloatArray | None,
        measure_index: IntArray | None,
        samples: FloatArray,
        name: str,
        index_name: str,
    ) -> tuple[FloatArray | None, object | None, BoolArray | None]:
        """Predict one measure matrix inside its trusted range, or repeat its default.

        Parameters
        ----------
        model : predictor, callable, or None
            Model called with the predicted rows, or through ``predict(rows)``. Tuple results
            contain value and metadata. A noncallable ``mean`` field supplies prediction data.
        default : array_like or None
            Finite values repeated per sample, or no measure group when absent or empty.
        trusted_range : numpy.ndarray or None
            Validated ``(2, n_dimensions)`` box ``[lower; upper]``, or None to predict every
            design.
        measure_index : numpy.ndarray or None
            Validated zero-based prediction columns to keep, in order, or None to keep every
            column. Construction ensures that a range or an index comes with its model.
        samples : numpy.ndarray
            Validated design matrix with one sample per row.
        name : str
            Measure-group name used in validation errors.
        index_name : str
            Name of the measure-index field, used in its error message.

        Returns
        -------
        measure : numpy.ndarray or None
            Response matrix with one row per design: finite predictions inside the range and
            ``+inf`` rows outside it. An absent model and default produce no measure matrix.
        metadata : object
            Original model output for the predicted rows. None when no model is configured,
            or when the range skipped every design.
        skipped : numpy.ndarray or None
            Boolean vector, true for each design outside the range. All false without a range.
            None when no model is configured.

        Raises
        ------
        ValueError
            If a prediction tuple has the wrong length, numeric values or rows are invalid,
            the range width differs from the design width, or the index selects a column at or
            above the prediction width.

        Notes
        -----
        Inspect a prediction's ``mean`` data field without invoking numeric ``mean`` methods.
        This distinguishes a structured prediction result from an ordinary NumPy value.
        """
        if model is None:
            measure = _repeat_default(default, samples.shape[0], f"default_{name}", finite=True)
            return measure, None, None
        # Step 1: decide applicability from the design coordinates only.
        is_predicted = np.ones(samples.shape[0], dtype=np.bool_)
        query = samples
        if trusted_range is not None:
            if trusted_range.shape[1] != samples.shape[1]:
                raise ValueError(f"the {name} trusted range must have one column per variable")
            is_predicted = np.all(
                (samples >= trusted_range[0]) & (samples <= trusted_range[1]), axis=1
            )
            query = samples[is_predicted]
        # Steps 2 and 3: predict the designs inside the range and require finite rows.
        prediction = model(query) if callable(model) else model.predict(query)
        prediction_output = prediction
        if isinstance(prediction, tuple):
            if len(prediction) != 2:
                raise ValueError("a surrogate prediction tuple must contain value and output")
            prediction, prediction_output = prediction
        mean_value = getattr(prediction, "mean", None)
        if mean_value is not None and not callable(mean_value):
            prediction = mean_value
        predicted_measure = as_output_group(prediction, query.shape[0], name=name, finite=True)
        # Step 4: keep the indexed columns of the validated prediction. A zero-row prediction
        # still declares its width, so the index check also holds when every design is skipped.
        if measure_index is not None:
            if np.any(measure_index >= predicted_measure.shape[1]):
                raise ValueError(f"{index_name} selects a column outside the prediction width")
            predicted_measure = predicted_measure[:, measure_index]
        if trusted_range is None:
            return predicted_measure, prediction_output, ~is_predicted
        # Step 5: a design outside the range keeps the +inf rejection signal.
        measure = np.full((samples.shape[0], predicted_measure.shape[1]), np.inf)
        measure[is_predicted] = predicted_measure
        if not np.any(is_predicted):
            prediction_output = None
        return measure, prediction_output, ~is_predicted


def _measure_index(value: ArrayLike, name: str) -> IntArray:
    """Validate a measure index and return a read-only ``int64`` copy.

    Parameters
    ----------
    value : array_like
        Candidate zero-based column indices: a nonempty one-dimensional array of nonnegative
        integers. Repeated entries are allowed.
    name : str
        Field name used in errors.

    Returns
    -------
    numpy.ndarray
        Read-only ``int64`` vector with the indices in the given order.

    Raises
    ------
    ValueError
        If the value is not one-dimensional, is empty, has a non-integer or Boolean entry, or has
        a negative entry. Also if an unsigned entry is above the largest ``int64`` value.

    Notes
    -----
    ``None`` already means "every column", so an empty index would give the same request a second
    spelling; it is rejected. A Boolean is not an integer index, also inside a list.
    The conversion of a ``uint64`` entry above the ``int64`` range wraps it to a negative value,
    which selects a column from the end. No prediction has that many columns, so the check
    rejects the entry before the conversion.
    """
    entries = np.asarray(value, dtype=object).reshape(-1)
    index = np.asarray(value)
    if (
        index.ndim != 1
        or index.size == 0
        or index.dtype.kind not in "iu"
        or any(isinstance(entry, (bool, np.bool_)) for entry in entries)
        or np.any(index < 0)
    ):
        raise ValueError(f"{name} must be None or a nonempty vector of nonnegative integers")
    if index.dtype.kind == "u" and np.any(index > np.uint64(np.iinfo(np.int64).max)):
        raise ValueError(
            f"{name} has an entry above the largest int64 value; "
            "no prediction has that many columns"
        )
    return cast(IntArray, read_only_array(index, dtype=np.int64))


def _trusted_range(value: ArrayLike, name: str) -> FloatArray:
    """Validate a trusted design range and return a read-only copy.

    Parameters
    ----------
    value : array_like
        Candidate box ``[lower; upper]`` with shape ``(2, n_dimensions)``. Infinite bounds
        are allowed. A lower bound above its upper bound gives a box that contains no design.
    name : str
        Field name used in errors.

    Returns
    -------
    numpy.ndarray
        Read-only ``float64`` copy of shape ``(2, n_dimensions)``.

    Raises
    ------
    ValueError
        If the value is not real, not two-dimensional, does not have two rows, or contains
        NaN.

    Notes
    -----
    The design-box test ``lower <= x <= upper`` is false for every comparison with NaN, so a
    NaN bound would silently skip its designs. The check rejects it instead.
    """

    box = as_float_array(value, name=name, ndim=2)
    if box.shape[0] != 2 or np.any(np.isnan(box)):
        raise ValueError(f"{name} must be a (2, n_dimensions) [lower; upper] box without NaN")
    return cast(FloatArray, read_only_array(box, dtype=np.float64))


@dataclass(frozen=True, slots=True, eq=False)
class FixedVariableDesignData(ImmutableArrayRecord):
    """Store bounds, starting values, and components after removing fixed design variables.

    :meth:`FixedVariableMapping.transform_design_data` creates this record. It removes the
    fixed entries and renumbers the remaining indices.

    Parameters
    ----------
    lower_bound, upper_bound, initial_design : numpy.ndarray or None
        Reduced vectors with one entry per free variable, or None when the full-design value
        was absent.
    component_indices : tuple of numpy.ndarray
        Component groups as free-variable indices, starting at zero for the first free
        variable. A group whose variables are all fixed becomes an empty array.
    """

    lower_bound: FloatArray | None
    upper_bound: FloatArray | None
    initial_design: FloatArray | None
    component_indices: tuple[IntArray, ...]


@dataclass(frozen=True, slots=True)
class FixedVariableMapping:
    """Expose free design variables and restore fixed values before calling the underlying mapping.

    The full design preserves original column positions while callers supply only the free
    columns. The mapping is frozen: a field cannot be reassigned after construction, and the
    stored index and value vectors are read-only copies. Pickle and copy restore the mapping
    through the constructor. The construction checks and the free indices computed from them
    therefore hold for every call.

    Parameters
    ----------
    mapping : BottomUpMapping
        Underlying mapping that accepts the complete design vector.
    n_dimension : int
        Number of variables in that complete design vector.
    fixed_indices : array_like of int
        Unique column indices in ``[0, n_dimension)``, starting at zero for the first
        variable. These columns are reconstructed with fixed values.
    fixed_values : array_like
        One finite value per fixed index.

    Raises
    ------
    ValueError
        If ``n_dimension`` is not a positive integer. Also if an index is not a nonnegative
        integer, lies outside the design, or is repeated. Also if the values are not finite or
        do not number one per index.
    """

    mapping: BottomUpMapping
    n_dimension: int
    fixed_indices: ArrayLike
    fixed_values: ArrayLike
    _free_indices: IntArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the full design width and the fixed-variable indices and values.

        No input arguments. The method reads ``n_dimension``, ``fixed_indices``, and
        ``fixed_values`` from this mapping. The underlying ``mapping`` remains borrowed.

        Returns
        -------
        None
            The method stores read-only copies of the integer index and real value vectors,
            and the sorted free indices. Invalid widths, repeated or out-of-range indices, and
            nonfinite values raise ``ValueError``.

        Notes
        -----
        ``n_dimension`` must be a positive non-Boolean integer. Distinct indices start at zero.
        Each fixed value restores one full-design column before evaluation. The copies keep a
        later write into the caller's input arrays from changing the mapping. The free indices
        depend only on these fields, so they are computed once here instead of in each batch.
        """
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
        free = np.asarray(
            np.setdiff1d(np.arange(self.n_dimension, dtype=np.int64), indices, assume_unique=True),
            dtype=np.int64,
        )
        object.__setattr__(self, "fixed_indices", read_only_array(indices))
        object.__setattr__(self, "fixed_values", read_only_array(values))
        object.__setattr__(self, "_free_indices", read_only_array(free))

    def __reduce__(
        self,
    ) -> tuple[type[FixedVariableMapping], tuple[BottomUpMapping, int, ArrayLike, ArrayLike]]:
        """Describe reconstruction of this mapping through its constructor for pickle and copy.

        No input arguments.

        Returns
        -------
        tuple
            ``(mapping_type, (mapping, n_dimension, fixed_indices, fixed_values))``. Pickle,
            ``copy.copy``, and ``copy.deepcopy`` call the constructor with these fields.

        Notes
        -----
        Pickle restores NumPy arrays as writable arrays and does not call ``__post_init__`` by
        default. A restored index vector could then change after the free indices were
        computed, and :meth:`expand` would leave a column unwritten. The constructor checks the
        fields again, stores read-only copies, and recomputes the free indices from them.
        """
        return type(self), (self.mapping, self.n_dimension, self.fixed_indices, self.fixed_values)

    @property
    def free_indices(self) -> IntArray:
        """Return the sorted indices starting at zero of the free design variables.

        No input arguments.

        Returns
        -------
        numpy.ndarray
            New one-dimensional integer array containing every non-fixed index in ascending
            order. Writes into it do not change the mapping.
        """

        return self._free_indices.copy()

    def expand(self, design_sample: FloatArray) -> FloatArray:
        """Insert fixed values into the free-variable samples to reconstruct complete designs.

        Parameters
        ----------
        design_sample : array_like
            Finite free-variable matrix with one design per row and one column per free
            variable, in :attr:`free_indices` order.

        Returns
        -------
        numpy.ndarray
            Full matrix with shape ``(n_samples, n_dimension)``.

        Raises
        ------
        ValueError
            If the samples are not finite or their width differs from the free-variable count.
        """

        samples = as_samples(design_sample)
        if samples.shape[1] != self._free_indices.size:
            raise ValueError("sample width does not match the number of free variables")
        full = np.empty((samples.shape[0], self.n_dimension), dtype=np.float64)
        full[:, self._free_indices] = samples
        full[:, cast(IntArray, self.fixed_indices)] = np.asarray(self.fixed_values)
        return full

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Restore fixed columns, then pass the complete designs to the underlying mapping.

        Parameters
        ----------
        design_sample : array_like
            Finite matrix containing only free-variable columns, with one design per row.

        Returns
        -------
        MappingResult
            Result of the underlying mapping for the reconstructed full designs, converted by
            :func:`coerce_mapping_result`.

        Raises
        ------
        ValueError
            If the samples are invalid for :meth:`expand`, or the underlying result has the
            wrong shape or contains NaN.
        TypeError
            If the underlying mapping returns an unsupported result type.
        """
        expanded = self.expand(design_sample)
        return coerce_mapping_result(self.mapping.response(expanded), expanded.shape[0])

    def reduce_bounds(self, lower: ArrayLike, upper: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Remove fixed-variable columns from the full-design bounds.

        Parameters
        ----------
        lower, upper : array_like
            Full-length finite bound vectors with ``n_dimension`` entries.

        Returns
        -------
        lower, upper : numpy.ndarray
            Bound vectors ordered by :attr:`free_indices`.

        Raises
        ------
        ValueError
            If a vector is not finite and one-dimensional with ``n_dimension`` entries.
        """

        lower_array = as_vector(lower, name="lower", size=self.n_dimension)
        upper_array = as_vector(upper, name="upper", size=self.n_dimension)
        return lower_array[self._free_indices], upper_array[self._free_indices]

    @classmethod
    def from_mask(
        cls,
        mapping: BottomUpMapping,
        is_fixed_variable: ArrayLike,
        fixed_values: ArrayLike,
    ) -> FixedVariableMapping:
        """Construct a fixed-variable mapping from a Boolean mask and the fixed values.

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

        Raises
        ------
        ValueError
            If the mask is not a nonempty Boolean vector, or the fixed values do not match the
            true entries.
        """

        mask = np.asarray(is_fixed_variable)
        if mask.ndim != 1 or mask.dtype != np.bool_ or mask.size == 0:
            raise ValueError("is_fixed_variable must be a non-empty boolean vector")
        return cls(mapping, mask.size, np.flatnonzero(mask), fixed_values)

    def transform_design_data(
        self,
        *,
        lower_bound: ArrayLike | None = None,
        upper_bound: ArrayLike | None = None,
        initial_design: ArrayLike | None = None,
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

        Raises
        ------
        ValueError
            If a supplied vector does not have ``n_dimension`` finite entries, or a component
            index is not a nonnegative integer inside the full design.
        """

        def reduced(value: ArrayLike | None, name: str) -> FloatArray | None:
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
            return as_vector(value, name=name, size=self.n_dimension)[self._free_indices]

        forward = np.full(self.n_dimension, -1, dtype=np.int64)
        forward[self._free_indices] = np.arange(self._free_indices.size, dtype=np.int64)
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
    """Validate integer indices starting at zero before conversion discards fractional parts.

    Parameters
    ----------
    value : array_like
        Scalar or vector of nonnegative integer indices.
    name : str
        Argument name used in errors.

    Returns
    -------
    numpy.ndarray
        One-dimensional ``int64`` index vector. A scalar becomes one entry.

    Raises
    ------
    ValueError
        If a value is not a finite nonnegative integer, or the value has more than one axis.
    """

    array = as_integer_array(value, name=name, minimum=0)
    if array.ndim > 1:
        raise ValueError(f"{name} must contain finite integer indices")
    return array.reshape(-1)


@dataclass(frozen=True, slots=True, eq=False)
class ContinuousMappingSetup(ImmutableArrayRecord):
    """Store a functional-variable mapping and design data expanded over its free nodes.

    :meth:`ContinuousVariableMapping.from_design_spaces` creates this record. A node is a
    location where a design value defines an interpolation curve.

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

    def response(self, design_sample: FunctionalDesignBatch, /) -> MappingResponse:
        """Evaluate functional designs, each represented by a tuple of interpolation functions.

        Parameters
        ----------
        design_sample : sequence of tuples of callables
            Batch passed by position, rather than by keyword name. Each tuple contains one
            real-valued interpolation function per functional variable.

        Returns
        -------
        MappingResponse
            One measure row per functional design in each supplied output, in one of
            the forms that :func:`coerce_mapping_result` accepts.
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

    Raises
    ------
    ValueError
        If a parameter-point vector is not finite and strictly increasing. Also if
        ``fixed_points`` has the wrong length or nonfinite entries. Also if one location has
        contradictory fixed values, or a variable has neither free nor fixed points.
    """

    system_function: FunctionalDesignMapping | Callable[[FunctionalDesignBatch], object]
    parameter_points: tuple[FloatArray, ...]
    fixed_points: tuple[tuple[FloatArray, FloatArray], ...] | None = None
    interpolator_factory: InterpolatorFactory = _default_interpolator_factory
    interpolation_options: Mapping[str, object] = field(
        default_factory=lambda: {"extrapolate": True}
    )

    def __post_init__(self) -> None:
        """Prepare free interpolation locations and consistent fixed support points.

        No input arguments. The method reads ``parameter_points``, optional ``fixed_points``,
        and ``interpolation_options`` from this mapping.

        Returns
        -------
        None
            The method stores finite real location vectors, fixed location/value pairs, and a
            copied option dictionary. Invalid grids, missing support, or conflicting fixed
            values raise ``ValueError``. No system response or interpolator is evaluated here.

        Notes
        -----
        Free locations must increase strictly. The method sorts and merges equal fixed
        locations only when their values agree exactly. It removes free locations covered by a
        fixed point, so one location cannot expose two independent design values. Each
        variable must retain at least one free or fixed point. An interpolator can impose
        further requirements.
        """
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

        No input arguments.

        Returns
        -------
        int
            Sum of the free parameter-point counts for all functional variables.
        """

        return sum(points.size for points in self.parameter_points)

    def response(self, design_sample: FloatArray) -> MappingResult:
        """Build one interpolation function per variable, then evaluate the system mapping.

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

        Raises
        ------
        ValueError
            If sample width differs from :attr:`n_discrete_values`.
        TypeError
            If the interpolator factory does not return a callable.

        Notes
        -----
        Each input row is partitioned according to ``parameter_points``: the first block of
        columns holds the free values of the first variable, and so on. Fixed and free points
        are sorted by location before the interpolator is built. Stable sorting keeps input
        order for equal sorting values.

        The default factory with no option other than ``extrapolate`` builds the PCHIP curves
        of all rows of one variable in one SciPy construction. The curves are bit-identical to
        separate constructions, as :func:`_pchip_curves_by_row` explains. Any other factory or
        option is called once per row and variable, in row order.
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
        if self.interpolator_factory is _default_interpolator_factory and set(
            interpolation_options
        ) <= {"extrapolate"}:
            curves_by_variable: list[list[Interpolator]] = []
            start = 0
            for count, x, fixed_y, order in prepared:
                # Node values of this variable for every row: free values, then the fixed
                # values, reordered by location.
                values = samples[:, start : start + count]
                start += count
                fixed = np.broadcast_to(fixed_y, (samples.shape[0], fixed_y.size))
                y = np.concatenate((values, fixed), axis=1)[:, order]
                curves_by_variable.append(_pchip_curves_by_row(x, y, interpolation_options))
            for row_curves in zip(*curves_by_variable, strict=True):
                functional_samples.append(tuple(_wrap_interpolator(curve) for curve in row_curves))
        else:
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
        return coerce_mapping_result(raw, samples.shape[0])

    @classmethod
    def from_design_spaces(
        cls,
        system_function: FunctionalDesignMapping | Callable[[FunctionalDesignBatch], object],
        base_variable_bounds: ArrayLike,
        functional_bounds: ArrayLike,
        initial_design: ArrayLike,
        *,
        component_indices: Sequence[object] = (),
        number_of_free_interpolation_nodes: int | Sequence[int] = 1,
        free_interpolation_nodes: Sequence[ArrayLike] | None = None,
        fixed_point_locations: ArrayLike | None = None,
        fixed_point_values: ArrayLike | None = None,
        interpolator_factory: InterpolatorFactory = _default_interpolator_factory,
        interpolation_options: Mapping[str, object] | None = None,
    ) -> ContinuousMappingSetup:
        """Construct a functional-variable mapping and expand design data over its nodes.

        The free interpolation nodes of each functional variable come from a uniform grid of
        ``number_of_free_interpolation_nodes`` nodes, or from the explicit coordinates of
        ``free_interpolation_nodes``. Fixed points then replace coincident free nodes, and the
        value bounds, the initial values, and the component indices expand over the remaining
        free nodes in both cases.

        Parameters
        ----------
        system_function : FunctionalDesignMapping or callable
            Function that evaluates a batch of functional designs. Each design is a tuple
            containing one generated interpolation function per functional variable. It
            returns one measure row per design in each supplied output, as described by
            :class:`FunctionalDesignMapping`.
        base_variable_bounds : array_like
            Finite, ordered location bounds (lower <= upper) of shape ``(2,
            n_functional_variables)``. Equal endpoints are a valid degenerate domain for a
            variable with one free node.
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
        free_interpolation_nodes : sequence of array_like or None, default=None
            Explicit free node coordinates: one nonempty, strictly increasing, finite vector per
            functional variable, inside the base-variable bounds (bounds included). They replace
            the uniform grid. ``None`` uses the grid. They cannot be combined with a node count
            other than one; the default count one is indistinguishable from an omitted count.
        fixed_point_locations, fixed_point_values : array_like, optional
            Equal row-by-variable matrices. NaN locations mark absent fixed points; values
            at present locations must be finite.
        interpolator_factory, interpolation_options : optional
            Interpolator construction function and its keyword/value arguments.

        Returns
        -------
        ContinuousMappingSetup
            Mapping plus expanded bounds, initial design, and component groups.

        Raises
        ------
        ValueError
            If a bound matrix does not have shape ``(2, n_functional_variables)``. Also if the
            location bounds are not finite and ordered. Also if an equal-endpoint location
            domain requests more than one free node. Also if the value bounds are reversed or
            contain NaN, or the initial design lies outside the value bounds. Also if a node
            count is not a positive integer or the fixed points are invalid. Also if a
            component index lies outside the functional variables. Also if
            ``free_interpolation_nodes`` has not one vector per functional variable (``"...must
            contain one node vector per functional variable"``), a vector is not nonempty,
            one-dimensional, finite, strictly increasing, and inside its bounds, or a node count
            other than one is also given (``"...cannot be combined..."``).

        Notes
        -----
        Two or more free nodes are equally spaced over each location interval, including both
        bounds; one free node lies at the midpoint. The midpoint is the symmetric one-node grid:
        it minimizes the largest distance to any domain point and never coincides with a fixed
        point at an endpoint. For an equal-endpoint domain, the midpoint is the endpoint itself.
        More nodes would coincide there, so that case raises. A fixed point at a node location
        replaces that free node. The value bounds and the initial value of a variable are
        repeated at each of its remaining free nodes. A variable whose nodes are all fixed
        exposes no free value and still produces an interpolation function.

        Explicit nodes place the free values where the design needs resolution, for example
        denser near a load. Example: nodes ``([0, 0.25, 1], [15])`` with a fixed point at
        ``0.25`` for the first variable leave the free nodes ``([0, 1], [15])``, so its value
        bounds and initial value appear twice and those of the second variable once.
        """

        base_bounds = _as_two_by_n(base_variable_bounds, "base_variable_bounds")
        value_bounds = _as_two_by_n(functional_bounds, "functional_bounds")
        if value_bounds.shape != base_bounds.shape:
            raise ValueError("base-variable and functional bounds must have equal shapes")
        if np.any(~np.isfinite(base_bounds)) or np.any(base_bounds[0] > base_bounds[1]):
            raise ValueError("base-variable bounds must be finite and ordered")
        if np.any(np.isnan(value_bounds)) or np.any(value_bounds[0] > value_bounds[1]):
            raise ValueError("functional_bounds must be ordered and contain no NaN")
        initial = as_vector(initial_design, name="initial_design", size=base_bounds.shape[1])
        if np.any(initial < value_bounds[0]) or np.any(initial > value_bounds[1]):
            raise ValueError("initial_design must lie within functional_bounds")
        free_node_count = _coerce_free_interpolation_node_count(
            number_of_free_interpolation_nodes,
            base_bounds.shape[1],
        )
        parameter_points: tuple[FloatArray, ...]
        if free_interpolation_nodes is not None:
            # A count other than one asks for a grid, which explicit nodes replace.
            if np.any(free_node_count != 1):
                raise ValueError(
                    "free_interpolation_nodes and number_of_free_interpolation_nodes cannot be "
                    "combined"
                )
            parameter_points = _explicit_free_nodes(free_interpolation_nodes, base_bounds)
        else:
            # An equal-endpoint location domain holds one distinct node: its midpoint is the
            # endpoint. Two or more nodes would coincide, so the interpolation grid would be
            # degenerate.
            degenerate_domain = base_bounds[0] == base_bounds[1]
            if np.any(degenerate_domain & (np.asarray(free_node_count) > 1)):
                raise ValueError(
                    "an equal-endpoint base-variable domain accepts only one free "
                    "interpolation node"
                )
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


def _pchip_curves_by_row(
    x: FloatArray,
    y: FloatArray,
    options: Mapping[str, object],
) -> list[Interpolator]:
    """Build the default interpolator of every row of a node-value matrix at once.

    Parameters
    ----------
    x : numpy.ndarray
        Strictly increasing finite support locations, at least one, shared by all rows.
    y : numpy.ndarray
        Finite support values with shape ``(n_rows, x.size)``, one curve per row.
    options : mapping
        Options of the default factory. Only ``extrapolate`` is supported.

    Returns
    -------
    list of callable
        One interpolator per row. Row ``i`` gives the same values as
        ``_default_interpolator_factory(x, y[i], **options)``.

    Notes
    -----
    The piecewise cubic Hermite interpolating polynomial (PCHIP) computes each node slope and
    each cubic coefficient of one curve from that curve's node values only, with elementwise
    operations. One :class:`scipy.interpolate.PchipInterpolator` over the node-by-row matrix
    ``y.T`` therefore holds the coefficients of every row, with shape
    ``(4, n_intervals, n_rows)``. They equal the coefficients of separate constructions bit
    for bit. Each row then gets a light piecewise polynomial (PPoly) over its own coefficient
    slice. This skips a second input validation and slope computation per row. One support
    point keeps the constant curve of the default factory.
    """

    if x.size == 1 or y.shape[0] == 0:
        return [_default_interpolator_factory(x, row, **options) for row in y]
    # SciPy interpolation loads only here; it is slow to import.
    from scipy.interpolate import PchipInterpolator, PPoly

    batch = PchipInterpolator(x, y.T, axis=0, **options)
    # Move the row axis first and copy once, so that each row's coefficients are contiguous.
    coefficients = np.ascontiguousarray(np.moveaxis(batch.c, 2, 0))
    return [
        cast(Interpolator, PPoly.construct_fast(row_coefficients, batch.x, batch.extrapolate))
        for row_coefficients in coefficients
    ]


def _wrap_interpolator(
    interpolator: Callable[[object], object],
) -> Callable[[object], FloatArray]:
    """Wrap an interpolator and convert each query result to a floating-point array.

    A wrapper that changes a callable's input or result convention is an adapter. A callable
    supports a parentheses call. This adapter converts the interpolator's results to the array
    representation required by downstream mappings.

    Parameters
    ----------
    interpolator : callable
        Function returned by the interpolator factory.

    Returns
    -------
    callable
        Function of a query array that returns the interpolated values as a real ``float64``
        array. It raises ``ValueError`` when the interpolator returns complex values.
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


def _as_two_by_n(value: ArrayLike, name: str) -> FloatArray:
    """Require a nonempty numeric matrix with lower and upper bound rows.

    Parameters
    ----------
    value : array_like
        Candidate bound matrix.
    name : str
        Argument name used in errors.

    Returns
    -------
    numpy.ndarray
        Real ``float64`` matrix with shape ``(2, n_variables)`` and at least one column. The
        caller checks finiteness and bound order.

    Raises
    ------
    ValueError
        If the value is complex or does not have that shape.
    """
    array = as_float_array(value, name=name)
    if array.ndim != 2 or array.shape[0] != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (2, n_variables)")
    return array


def _explicit_free_nodes(
    nodes: Sequence[ArrayLike], base_bounds: FloatArray
) -> tuple[FloatArray, ...]:
    """Validate explicit free node coordinates, one vector per functional variable.

    Parameters
    ----------
    nodes : sequence of array_like
        One candidate node vector per functional variable.
    base_bounds : numpy.ndarray
        Validated finite, ordered location bounds of shape ``(2, n_functional_variables)``.

    Returns
    -------
    tuple of numpy.ndarray
        One ``float64`` node vector per functional variable, in variable order.

    Raises
    ------
    ValueError
        If the number of vectors differs from the number of functional variables, or a vector is
        empty, not one-dimensional, not real, not finite, not strictly increasing, or outside the
        bounds of its variable.
    """
    if isinstance(nodes, (str, bytes)) or len(nodes) != base_bounds.shape[1]:
        raise ValueError(
            "free_interpolation_nodes must contain one node vector per functional variable"
        )
    vectors: list[FloatArray] = []
    for index, value in enumerate(nodes):
        vector = np.asarray(value)
        if (
            vector.ndim != 1
            or vector.size == 0
            or vector.dtype.kind not in "iuf"
            or not np.all(np.isfinite(vector))
            or np.any(np.diff(vector) <= 0)
            or vector[0] < base_bounds[0, index]
            or vector[-1] > base_bounds[1, index]
        ):
            raise ValueError(
                "free_interpolation_nodes must be strictly increasing finite vectors inside "
                "the base-variable bounds"
            )
        vectors.append(np.asarray(vector, dtype=np.float64))
    return tuple(vectors)


def _coerce_free_interpolation_node_count(
    value: int | Sequence[int],
    n_dimension: int,
) -> IntArray:
    """Validate positive node counts and expand a scalar count to every functional variable.

    Parameters
    ----------
    value : int or sequence of int
        One count for all variables, or one count per variable.
    n_dimension : int
        Number of functional variables.

    Returns
    -------
    numpy.ndarray
        ``int64`` vector of ``n_dimension`` counts, each at least one.

    Raises
    ------
    ValueError
        If a count is not a positive integer or the vector length differs from
        ``n_dimension``.
    """
    raw = as_integer_array(value, name="number_of_free_interpolation_nodes", minimum=1)
    result = np.full(n_dimension, int(raw), dtype=np.int64) if raw.ndim == 0 else raw
    if result.ndim != 1 or result.size != n_dimension:
        raise ValueError("number_of_free_interpolation_nodes must contain one integer per variable")
    if np.any(result <= 0):
        raise ValueError("number_of_free_interpolation_nodes must be positive")
    return result


def _coerce_fixed_point_matrices(
    locations: ArrayLike | None,
    values: ArrayLike | None,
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
