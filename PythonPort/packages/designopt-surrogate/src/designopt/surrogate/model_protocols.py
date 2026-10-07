"""Define shared prediction values and model interfaces for surrogate consumers.

Validate real observations, row alignment, and selected output columns.
Concrete model families use these shared interfaces without depending on one another.
This module imports only core array interfaces.

A Python Protocol specifies required attributes and methods without requiring
inheritance from a common model class. Matching these members is structural typing.
Sample-major arrays contain one row per design and one column per coordinate or
response.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any, Literal, Protocol, Self, cast, runtime_checkable

import numpy as np

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray

type FitFailureKind = Literal["convergence", "numerical"]
type MeasureSelection = int | Sequence[int] | Sequence[bool] | IntArray | BoolArray | None


class _OptimizerConvergenceError(RuntimeError):
    """Identify a completed optimizer run that did not converge successfully."""


def _real_numeric_array(value: object, name: str) -> FloatArray:
    """Reject nonnumeric or complex observations before converting their dtype.

    Dtype is NumPy's name for the numeric storage type used by an array.
    Converting accepted inputs to the required floating-point type is type coercion.
    Reject complex values first so coercion cannot discard imaginary components.
    """
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric values")
    return np.asarray(raw, dtype=np.float64)


def _column_mean_scale(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute unit-invariant column means and population standard deviations.

    Scaling before averaging and squaring avoids losing small nonconstant
    columns to underflow. Exactly constant columns use a unit divisor.

    Population standard deviation uses the full supplied column count rather than a
    sample correction.
    Underflow occurs when a nonzero computed magnitude is too small for its floating-
    point storage.
    """
    magnitude = np.max(np.abs(values), axis=0)
    divisor = np.where(magnitude == 0.0, 1.0, magnitude)
    normalized = values / divisor
    mean = np.mean(normalized, axis=0) * divisor
    scale = np.std(normalized, axis=0) * divisor
    return mean, np.where(scale == 0.0, 1.0, scale)


def _matrix(value: FloatArray, name: str) -> FloatArray:
    """Normalize a finite vector or matrix to a sample-major (one row per sample) two-dimensional
    array.

    A vector gains one output column. The new length-one axis is a singleton dimension.
    """
    array = _real_numeric_array(value, name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one- or two-dimensional array")
    return array


def _training_matrices(
    design_samples: FloatArray,
    measures: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Filter paired design/measure matrices to rows finite in every column."""
    x = _real_numeric_array(design_samples, "design_samples")
    y = _real_numeric_array(measures, "measures")
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("training data must be sample-major matrices with matching rows")
    valid = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(y), axis=1)
    x, y = x[valid], y[valid]
    if x.shape[0] == 0:
        raise ValueError("no finite training samples are available")
    return x, y


def _appended_training_matrices(
    design_samples: FloatArray,
    measures: FloatArray,
    previous_designs: FloatArray | None,
    previous_measures: FloatArray | None,
) -> tuple[FloatArray, FloatArray]:
    """Normalize a new training batch and append compatible fitted observations.

    Parameters
    ----------
    design_samples, measures : ndarray
        New paired observations. Rows containing NaN or infinite values are removed;
        at least one finite new row is required.
    previous_designs, previous_measures : ndarray or None
        Previously accepted training matrices. If either is unavailable, return
        only the normalized new batch.

    Returns
    -------
    tuple of ndarray
        Combined sample-major (one row per sample) designs and measures with matching widths.
    """
    x, y = _training_matrices(design_samples, measures)
    if previous_designs is None or previous_measures is None:
        return x, y
    if x.shape[1] != previous_designs.shape[1] or y.shape[1] != previous_measures.shape[1]:
        raise ValueError("new data dimensions must match the fitted data")
    return np.vstack((previous_designs, x)), np.vstack((previous_measures, y))


@dataclass(frozen=True, slots=True, eq=False)
class Prediction(ImmutableArrayRecord):
    """Mean predictions and optional marginal standard deviations.

    Notes
    -----
    Mean and deviation matrices pair each design row with each output column. None means
    uncertainty is unavailable; a numeric zero deviation means a deterministic (reproducible for the
    same inputs)
    prediction.

    Marginal uncertainty describes each output separately rather than joint output
    correlations.
    A deterministic prediction has no modeled variation. The record prevents field
    reassignment and protects independent array copies against ordinary writes.
    These numeric results are immutable through the public fields.
    """

    mean: FloatArray
    standard_deviation: FloatArray | None = None
    uncertainty_kind: Literal["response", "latent"] | None = None

    def __post_init__(self) -> None:
        mean = _matrix(self.mean, "mean")
        if self.uncertainty_kind not in (None, "response", "latent"):
            raise ValueError("uncertainty_kind must be response, latent, or None")
        object.__setattr__(self, "mean", mean)
        if self.standard_deviation is not None:
            deviation = _matrix(self.standard_deviation, "standard_deviation")
            if deviation.shape != mean.shape or np.any(deviation < 0):
                raise ValueError("standard_deviation must be nonnegative and match mean")
            object.__setattr__(self, "standard_deviation", deviation)
        ImmutableArrayRecord.__post_init__(self)


def _measure_selection_indices(measure_index: MeasureSelection, output_width: int) -> IntArray:
    """Resolve public output selection while keeping empty defaults distinct from masks.

    Parameters
    ----------
    measure_index : int, sequence of int, Boolean vector, or None
        Zero-based output selection. None and empty numeric sequences select all
        outputs. A Boolean vector must have one entry per output.
    output_width : int
        Number of output columns available from the fitted predictor.

    Returns
    -------
    ndarray of int
        Selected columns. Numeric selections preserve order and repeats.
        Boolean selections retain true entries; an all-false mask selects none.

    Raises
    ------
    ValueError
        If indices are not finite integers or a mask has the wrong dimensions.
    IndexError
        If a numeric index is outside the available output columns.

    Notes
    -----
    Resolve public defaults before applying column selection. This keeps the
    empty default distinct from a Boolean mask that explicitly requests no work.
    """
    if measure_index is None:
        return np.arange(output_width, dtype=np.int64)
    raw = np.asarray(measure_index)
    if raw.dtype == np.bool_:
        if raw.ndim != 1 or raw.size != output_width:
            raise ValueError("measure_index Boolean mask must match the output width")
        return np.flatnonzero(raw)
    if (
        np.iscomplexobj(raw)
        or not np.issubdtype(raw.dtype, np.number)
        or np.any(~np.isfinite(raw))
        or np.any(raw != np.trunc(raw))
    ):
        raise ValueError("measure_index must contain finite integers or a Boolean vector")
    if np.any(raw < 0) or np.any(raw >= output_width):
        raise IndexError("measure_index contains an unavailable output column")
    indices = np.asarray(raw, dtype=np.int64).reshape(-1)
    return np.arange(output_width, dtype=np.int64) if indices.size == 0 else indices


def select_prediction(
    prediction: Prediction,
    measure_index: MeasureSelection = None,
) -> Prediction:
    """Select zero-based output measures from a prediction.

    A caller can select output measures by an optional measure index.
    Keeping selection as a shared function lets third-party Python surrogate
    implementations retain the small ``predict(samples)`` protocol.

    Parameters
    ----------
    prediction : Prediction
        Sample-major (one row per sample) predictive means and optional standard deviations.
    measure_index : int, sequence of int, or Boolean vector, optional
        Zero-based output columns to retain. ``None`` or an empty numeric sequence
        retains every output. A Boolean vector must match the output width;
        its true entries select outputs. An all-false mask selects zero columns.

    Returns
    -------
    Prediction
        Prediction containing the selected columns in the requested order.

    Raises
    ------
    IndexError
        If any requested output index is outside the available range.

    Notes
    -----
    Apply the same output-column selection to means and available deviations. Preserve
    the uncertainty metadata so acquisition can identify the supplied quantity.

    Zero-based indexing starts at zero. A protocol is the required prediction interface,
    independent of a concrete model class.
    An acquisition function ranks designs for the next expensive evaluation.
    """

    if measure_index is None:
        return prediction
    indices = _measure_selection_indices(measure_index, prediction.mean.shape[1])
    if np.asarray(measure_index).size == 0:
        return prediction
    deviation = prediction.standard_deviation
    return Prediction(
        prediction.mean[:, indices],
        None if deviation is None else deviation[:, indices],
        prediction.uncertainty_kind,
    )


def validate_prediction_batch(
    prediction: Prediction,
    expected_rows: int,
    expected_columns: int | None = None,
) -> Prediction:
    """Require one finite prediction row per query and the declared output width.

    Parameters
    ----------
    prediction : Prediction
        Independently validated prediction value returned by a collaborator.
    expected_rows : int
        Number of requested query rows, including zero for a known-width batch.
    expected_columns : int, optional
        Required response width when the consumer knows its required array dimensions.

    Returns
    -------
    Prediction
        The accepted immutable (cannot be changed) prediction.

    Raises
    ------
    ValueError
        If the prediction batch is not aligned with the requested required array dimensions.
    """
    if not isinstance(prediction, Prediction):
        raise ValueError("prediction_batch must be a Prediction")
    if prediction.mean.shape[0] != expected_rows or (
        expected_columns is not None and prediction.mean.shape[1] != expected_columns
    ):
        raise ValueError("prediction_batch must match query rows and output width")
    return prediction


def predict_measures(
    model: PredictionModel,
    design_samples: FloatArray,
    measure_index: MeasureSelection = None,
) -> Prediction:
    """Predict all or selected zero-based (first index is 0) measures from any surrogate model.

    Parameters
    ----------
    model : PredictionModel
        Fitted surrogate implementing the common prediction protocol.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Sample-major (one row per sample) query designs.
    measure_index : int, sequence of int, or Boolean vector, optional
        Zero-based output columns to retain. ``None`` and empty numeric sequences
        select all outputs. An all-false mask selects no outputs.

    Returns
    -------
    Prediction
        Selected mean and optional standard-deviation columns, each with
        ``n_samples`` rows.

    Raises
    ------
    TypeError
        If a declared selection call cannot bind, or the predictor raises TypeError.

    Notes
    -----
    Models with an explicit ``measure_index`` keyword parameter receive the
    selection directly. Built-in Gaussian-process and estimator adapters can
    therefore bypass backend work for zero selected outputs. Other predictors
    retain the minimal positional protocol; select their returned columns.
    Resolve the current bound prediction method for this query. Bind a declared
    keyword call before invocation, without catching errors from the predictor.
    """

    designs = _matrix(design_samples, "design_samples")
    predictor = model.predict
    try:
        prediction_signature = signature(predictor)
    except (TypeError, ValueError):
        prediction_signature = None
    selection_parameter = (
        None
        if prediction_signature is None
        else prediction_signature.parameters.get("measure_index")
    )
    accepts_selection = selection_parameter is not None and selection_parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    )
    if prediction_signature is not None and accepts_selection:
        prediction_signature.bind(designs, measure_index=measure_index)
        return validate_prediction_batch(
            cast(Any, predictor)(designs, measure_index=measure_index), designs.shape[0]
        )
    return select_prediction(
        validate_prediction_batch(predictor(designs), designs.shape[0]), measure_index
    )


class PredictionModel(Protocol):
    """Minimal finite sample-major (one row per sample) prediction capability.

    A Python Protocol specifies required methods without requiring inheritance.
    Matching the required members is called structural typing. Sample-
    major means one row per design.
    """

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return one prediction row per design."""
        ...


def _acquisition_prediction(model: PredictionModel, designs: FloatArray) -> Prediction:
    """Query latent uncertainty when the predictor accepts its explicit keyword.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor. A keyword-capable uncertainty_kind parameter accepts latent.
        Opaque predictors and positional-only options retain the ordinary design call.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated sample-major (one row per sample) acquisition query designs.

    Returns
    -------
    Prediction
        Query-aligned prediction, preserving its named uncertainty metadata.

    Raises
    ------
    ValueError
        If the predictor returns a malformed batch.
    TypeError
        If a declared keyword call cannot bind, or the predictor raises TypeError.

    Notes
    -----
    Built-in Gaussian process (GP) public predictions default to response uncertainty. Existing
    acquisitions use latent function uncertainty explicitly, including when
    invoked directly outside a learning workflow. Generic collaborators own
    the uncertainty supplied through their ordinary prediction input and result rules.

    Inspect the public prediction signature before invoking the predictor.
    Signature inspection identifies parameters without calling the model.
    Bind the declared keyword call before invocation. Binding checks argument compatibility.
    If inspection is unavailable, use the minimal positional prediction protocol.
    Keep this decision local to the query; a replaced or refitted model has no stale plan.
    Predictor exceptions propagate. They never cause a second call with different arguments.

    Latent uncertainty describes the underlying fitted function. Response uncertainty
    additionally includes modeled observation noise.
    An acquisition function ranks designs for the next expensive evaluation.
    """
    predictor = model.predict
    try:
        prediction_signature = signature(predictor)
    except (TypeError, ValueError):
        prediction_signature = None
    uncertainty_parameter = (
        None
        if prediction_signature is None
        else prediction_signature.parameters.get("uncertainty_kind")
    )
    accepts_uncertainty = uncertainty_parameter is not None and uncertainty_parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    )
    if prediction_signature is not None and accepts_uncertainty:
        prediction_signature.bind(designs, uncertainty_kind="latent")
        prediction = cast(Any, predictor)(designs, uncertainty_kind="latent")
    else:
        prediction = predictor(designs)
    return validate_prediction_batch(prediction, designs.shape[0])


class TrainableModel(PredictionModel, Protocol):
    """Prediction capability with paired-data fitting.

    A Python Protocol specifies the fitting and prediction methods without requiring
    inheritance.
    Matching the required members is called structural typing.
    Paired data keeps each design and its observed response in corresponding rows.
    """

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit paired sample-major (one row per sample) designs and responses."""
        ...


class RetainedPredictionModel(PredictionModel, Protocol):
    """Prediction capability with readable accepted training observations.

    A Python Protocol specifies readable training arrays and prediction methods without
    requiring inheritance.
    Matching the required members is called structural typing.
    """

    @property
    def design_samples(self) -> FloatArray | None:
        """Return paired sample-major (one row per sample) input designs, or None before fitting."""
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Return paired sample-major (one row per sample) responses, or None before fitting."""
        ...


class UpdatingModel(TrainableModel, Protocol):
    """Fitted models supporting appended observations.

    A Python Protocol specifies required methods without requiring inheritance.
    Matching the required members is called structural typing. Updating
    adds new paired observations to training data.
    """

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and return the updated model."""
        ...


@runtime_checkable
class SurrogateModel(UpdatingModel, Protocol):
    """Fitting, prediction, updating, and retained training data for learning workflows.

    A Python Protocol specifies these required attributes and methods without requiring
    inheritance from a common model class.
    Matching the required members is called structural typing.
    A surrogate is a fitted approximation of an expensive response calculation.
    """

    @property
    def design_samples(self) -> FloatArray | None:
        """Return fitted sample-major (one row per sample) input designs, or ``None`` before
        fitting.

        Returns
        -------
        ndarray of shape (n_training_samples, n_dimensions) or None
            A copy or stored view of the accepted finite training designs.
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Return fitted output measures, or ``None`` before fitting.

        Returns
        -------
        ndarray of shape (n_training_samples, n_measures) or None
            Finite measures paired with :attr:`design_samples`.
        """
        ...

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit the model from paired sample-major (one row per sample) training data.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs; rows containing NaN or infinite data may be discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired row-for-row with ``design_samples``.

        Returns
        -------
        Self
            The fitted model instance.
        """
        ...

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and refit the model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses matching the fitted input and output widths.

        Returns
        -------
        Self
            The refitted model instance.
        """
        ...

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict output means and optional marginal uncertainty.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Means and optional standard deviations of shape
            ``(n_samples, n_measures)``.
        """
        ...


def _positive_integer(value: int, name: str) -> int:
    """Validate a non-Boolean positive integer resource limit."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


__all__ = [
    "Prediction",
    "PredictionModel",
    "RetainedPredictionModel",
    "SurrogateModel",
    "TrainableModel",
    "UpdatingModel",
    "predict_measures",
    "select_prediction",
    "validate_prediction_batch",
]
