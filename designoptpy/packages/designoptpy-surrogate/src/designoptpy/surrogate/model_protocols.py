# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define shared prediction values and model interfaces for surrogate consumers.

The module validates real observations, row alignment, and selected output columns.
Concrete model families use these shared interfaces without depending on one another.
This module imports only core array interfaces.

A Python Protocol specifies required attributes and methods without requiring
inheritance from a common model class. Matching these members is structural typing.
Sample-major arrays contain one row per design and one column per coordinate or
response. A built-in model predicts with the configuration of its last successful fit.
A changed configuration field takes effect at the next ``fit`` or ``update``.

Each workflow requests only the capabilities that it uses, so a custom model needs only
those members:

- ``PredictionModel`` (``predict``): ``predict_measures``, ``validate_uncertainty_threshold``.
- ``TrainableModel`` (adds ``fit``): ``cross_validate``.
- ``UpdatingModel`` (adds ``update``): the base of ``SurrogateModel``.
- ``RetainedPredictionModel`` (``predict``, ``design_samples``, ``measures``): the regional
  samplers, the candidate strategies, ``find_uncertainty_score``, and
  ``plot_surrogate_boundary``.
- ``SurrogateModel`` (all of the above): the active-learning trainers and
  ``plot_top_down_iteration_progress``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray

type FitFailureKind = Literal["convergence", "numerical"]
type MeasureSelection = int | Sequence[int] | Sequence[bool] | IntArray | BoolArray | None


class _OptimizerConvergenceError(RuntimeError):
    """Identify a completed optimizer run that did not converge successfully."""


def _real_numeric_array(value: ArrayLike, name: str) -> FloatArray:
    """Reject nonnumeric or complex observations before converting their dtype.

    Parameters
    ----------
    value : array_like
        Candidate observations of any shape. Integer and real floating-point values are
        accepted. NaN and infinite values pass this check; callers that need finite data
        check them separately.
    name : str
        Argument name used in the error message.

    Returns
    -------
    ndarray of float64
        Array with the same shape as ``value``. NumPy does not copy a float64 input, so
        the result can share memory with ``value``.

    Raises
    ------
    ValueError
        If ``value`` is complex or has a nonnumeric dtype. NumPy does not count Boolean
        arrays as numeric, so Boolean input is rejected too.

    Notes
    -----
    Dtype is NumPy's name for the numeric storage type used by an array.
    Converting accepted inputs to the required floating-point type is type coercion.
    The function rejects complex values first so coercion cannot discard imaginary
    components.
    """
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric values")
    return np.asarray(raw, dtype=np.float64)


def _column_mean_scale(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute unit-invariant column means and population standard deviations.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_columns)
        Finite real matrix with at least one row.

    Returns
    -------
    mean : ndarray of shape (n_columns,)
        Column means.
    scale : ndarray of shape (n_columns,)
        Positive column standard deviations. An exactly constant column gets scale 1.

    Notes
    -----
    Divide each column by its largest magnitude, average and square the scaled
    values, and multiply the result back by that magnitude. Scaling before averaging
    and squaring avoids losing small nonconstant columns to underflow. Underflow occurs
    when a nonzero computed magnitude is too small for its floating-point storage.
    An all-zero column uses the divisor 1. An exactly constant column uses scale 1, so
    standardization never divides by zero.

    The population standard deviation divides by the row count ``n_rows``, not by
    ``n_rows - 1``. It applies no sample correction.
    """
    magnitude = np.max(np.abs(values), axis=0)
    divisor = np.where(magnitude == 0.0, 1.0, magnitude)
    normalized = values / divisor
    mean = np.mean(normalized, axis=0) * divisor
    scale = np.std(normalized, axis=0) * divisor
    return mean, np.where(scale == 0.0, 1.0, scale)


def _matrix(value: FloatArray, name: str) -> FloatArray:
    """Convert a finite vector or matrix to a two-dimensional sample-major array.

    Parameters
    ----------
    value : array_like of shape (n_rows,) or (n_rows, n_columns)
        Finite real values.
    name : str
        Argument name used in the error message.

    Returns
    -------
    ndarray of float64, shape (n_rows, n_columns)
        Sample-major matrix: one row per sample. A vector becomes one column.

    Raises
    ------
    ValueError
        If ``value`` is complex, nonnumeric, not one- or two-dimensional, or contains
        NaN or infinite values.

    Notes
    -----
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
    """Filter paired design/measure matrices to rows finite in every column.

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Real training designs. Sample-major means one row per sample.
    measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
        Real responses paired row-for-row with ``design_samples``. A vector becomes
        one column.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
        Rows of ``design_samples`` whose design and response values are all finite.
    responses : ndarray of shape (n_finite, n_measures)
        The paired response rows. ``n_finite`` is at least 1.

    Raises
    ------
    ValueError
        If the arrays are complex or nonnumeric, are not paired sample-major matrices,
        or no row is finite in every column.

    Notes
    -----
    Every model family applies this rule to each fit and update batch. An update
    therefore cannot report success without adding a finite row. This rule is
    complete-case filtering: one mask applies to every output column, so all outputs
    share one set of training rows.
    """
    x, y, _ = _finite_training_rows(design_samples, measures)
    return x, y


def _finite_training_rows(
    design_samples: FloatArray,
    measures: FloatArray,
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Filter paired training matrices and return the mask of the retained rows.

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Real training designs, one row per sample.
    measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
        Real responses paired row-for-row with ``design_samples``.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
        New array of the rows whose design and response values are all finite.
    responses : ndarray of shape (n_finite, n_measures)
        New array of the paired response rows.
    valid : ndarray of bool, shape (n_samples,)
        True for each retained input row, so row-aligned data such as observation
        weights can follow the same rule.

    Raises
    ------
    ValueError
        As stated in :func:`_training_matrices`.

    Notes
    -----
    Boolean indexing always copies, so the returned matrices never share memory with the
    caller's arrays.
    """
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
    return x, y, valid


def _training_row_record(valid: BoolArray) -> tuple[IntArray, int]:
    """Return the accepted row indices and the discarded row count of one fit.

    Parameters
    ----------
    valid : ndarray of bool, shape (n_samples,)
        True for each input row of the fit whose design and response values are all
        finite, as :func:`_finite_training_rows` returns it.

    Returns
    -------
    accepted_rows : ndarray of int64, shape (n_accepted,)
        Ascending zero-based indices of the kept input rows.
    discarded_rows : int
        Number of input rows that the fit removed, ``n_samples - n_accepted``.

    Notes
    -----
    The indices use the coordinates of the rows passed to the fit. The discarded indices
    are the complement of ``accepted_rows`` in ``range(n_samples)``. An update passes
    ``[previous accepted rows; new rows as passed]`` to its fit (see
    :func:`_appended_training_matrices`), so its record uses the coordinates of that
    combined matrix.
    """
    accepted = np.flatnonzero(valid).astype(np.int64)
    return accepted, int(valid.size - accepted.size)


def _appended_training_matrices(
    design_samples: FloatArray,
    measures: FloatArray,
    previous_designs: FloatArray | None,
    previous_measures: FloatArray | None,
) -> tuple[FloatArray, FloatArray]:
    """Check a new training batch and append it, as passed, to the fitted observations.

    Parameters
    ----------
    design_samples, measures : ndarray
        New paired observations. At least one new row must be finite in every column.
        Rows with NaN or infinite values stay in the result; the fit removes them.
    previous_designs, previous_measures : ndarray or None
        Previously accepted training matrices. If either is unavailable, return
        only the new batch.

    Returns
    -------
    tuple of ndarray
        Combined sample-major (one row per sample) designs and measures with matching
        widths: the previous rows first, then every new row in the order passed.

    Raises
    ------
    ValueError
        If the new batch has no finite row or its widths differ from the fitted widths.

    Notes
    -----
    The fit of the combined matrix removes the same rows as a fit of the filtered batch,
    in the same order, so the fitted model does not change. Keeping the new rows as
    passed lets the fit record its accepted and discarded rows in the coordinates
    ``[previous rows; new rows as passed]`` (:func:`_training_row_record`). The previous
    rows are finite, so the fit always keeps them.
    """
    x = _real_numeric_array(design_samples, "design_samples")
    y = _real_numeric_array(measures, "measures")
    if y.ndim == 1:
        y = y[:, None]
    # Apply the shared training-row rule to the new batch: an update must add a finite row.
    _training_matrices(x, y)
    if previous_designs is None or previous_measures is None:
        return x, y
    if x.shape[1] != previous_designs.shape[1] or y.shape[1] != previous_measures.shape[1]:
        raise ValueError("new data dimensions must match the fitted data")
    return np.vstack((previous_designs, x)), np.vstack((previous_measures, y))


@dataclass(frozen=True, slots=True, eq=False)
class Prediction(ImmutableArrayRecord):
    """Mean predictions and optional marginal standard deviations.

    Parameters
    ----------
    mean : ndarray of shape (n_samples, n_outputs) or (n_samples,)
        Finite predicted means. A vector becomes one output column.
    standard_deviation : ndarray or None, default=None
        Finite nonnegative deviations with the shape of ``mean``. None means that
        uncertainty is unavailable.
    uncertainty_kind : {"response", "latent"} or None, default=None
        Name of the uncertainty quantity. Response uncertainty includes observation
        noise; latent uncertainty excludes it. None means not named.

    Raises
    ------
    ValueError
        If an array is not finite. If the shapes differ. If a deviation is negative. If
        ``uncertainty_kind`` is not a supported name. A nonfinite mean raises the owned
        message ``"prediction mean is not finite: ..."``, which names the overflow cause
        and the remedy.

    Notes
    -----
    Mean and deviation matrices pair each design row with each output column. None means
    uncertainty is unavailable; a numeric zero deviation means a deterministic prediction.

    A finite fitted model gives a nonfinite mean only when the response arithmetic
    leaves the float64 range (about ``1.8e308``), for example for a polynomial query far
    from the training data. This lies outside ordinary engineering magnitudes, so the
    record raises an owned error instead of rescaling. Every surrogate builds its result
    through this record, so this one check gives the same owned error for every family.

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
        # Check finiteness first, so an overflow names its cause and not the array format.
        """Validate prediction matrices and retain independent read-only arrays.

        No call-time inputs.

        The method reads ``mean``, the optional ``standard_deviation``, and
        ``uncertainty_kind``. It normalizes finite real predictions to sample-major
        matrices. Supplied deviations are finite, nonnegative, and the same shape as the
        mean. The uncertainty kind is response, latent, or None. The method stores
        independent read-only arrays. None means that the model did not report
        uncertainty; it does not mean zero uncertainty.

        Returns
        -------
        None
            No return value.
        """
        raw_mean = _real_numeric_array(self.mean, "mean")
        if not np.all(np.isfinite(raw_mean)):
            raise ValueError(
                "prediction mean is not finite: the fitted response overflowed float64 or "
                "the model has nonfinite coefficients; scale the design variables or query "
                "closer to the training data"
            )
        # The mean is finite, so only its shape remains: the rule of _matrix with one scan.
        mean = raw_mean[:, None] if raw_mean.ndim == 1 else raw_mean
        if mean.ndim != 2:
            raise ValueError("mean must be a finite one- or two-dimensional array")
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
    The function resolves public defaults before it applies column selection. This keeps
    the empty default distinct from a Boolean mask that explicitly requests no work.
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

    Keeping selection as a shared function lets third-party Python surrogate
    implementations retain the small ``predict(samples)`` protocol.

    Parameters
    ----------
    prediction : Prediction
        Sample-major (one row per sample) predictive means and optional standard
        deviations.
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
    ValueError
        If numeric indices are not finite integers, or if a Boolean mask is not a
        vector with one entry per output.
    IndexError
        If any requested output index is outside the available range.

    Notes
    -----
    The function applies the same output-column selection to means and available
    deviations. It preserves the uncertainty metadata so acquisition can identify the
    supplied quantity.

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
        Nonnegative number of requested query rows. Zero is valid for an empty batch.
    expected_columns : int, optional
        Required number of output columns. None skips the column check.

    Returns
    -------
    Prediction
        The same prediction object, unchanged. Its fields are immutable (cannot be
        changed).

    Raises
    ------
    ValueError
        If ``prediction`` is not a :class:`Prediction`, its mean does not have
        ``expected_rows`` rows, or its mean does not have ``expected_columns`` columns.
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
    ValueError
        If ``design_samples`` is not a finite real vector or matrix. If the model does
        not return a :class:`Prediction` with ``n_samples`` rows. If ``measure_index`` is
        invalid as described in :func:`select_prediction`.
    IndexError
        If ``measure_index`` requests an unavailable output column.

    Notes
    -----
    Errors raised by the model's own ``predict`` or ``predict_selected`` propagate
    unchanged.

    A model that provides ``predict_selected(design_samples, measure_index)`` computes
    only the selected outputs. The built-in Gaussian-process and scikit-learn adapters
    provide it, so they skip backend work for zero selected outputs. Other predictors
    receive the minimal ``predict(design_samples)`` call; this function then selects the
    returned columns.
    The method name is the explicit capability. This function never inspects parameter
    lists, so a wrapped model receives the same call as the original model.
    """

    designs = _matrix(design_samples, "design_samples")
    predict_selected = getattr(model, "predict_selected", None)
    if predict_selected is not None:
        return validate_prediction_batch(predict_selected(designs, measure_index), designs.shape[0])
    return select_prediction(
        validate_prediction_batch(model.predict(designs), designs.shape[0]), measure_index
    )


class PredictionModel(Protocol):
    """Minimal finite sample-major prediction capability.

    A Python Protocol specifies required methods without requiring inheritance.
    Matching the required members is called structural typing. Sample-major means
    one row per design.
    """

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return one prediction row per design.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite sample-major query designs: one row per design.

        Returns
        -------
        Prediction
            Finite means with ``n_samples`` rows and one column per output, plus optional
            nonnegative standard deviations of the same shape.
        """
        ...


def _acquisition_prediction(
    model: PredictionModel,
    designs: FloatArray,
    measure_index: MeasureSelection = None,
) -> Prediction:
    """Predict acquisition designs with latent uncertainty when the model provides it.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor. A model that provides ``predict_latent(design_samples)`` returns
        latent uncertainty from it. Other models receive the ordinary ``predict`` call.
        With ``measure_index``, a model that provides
        ``predict_latent_selected(design_samples, measure_index)`` computes only the
        selected outputs.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated sample-major (one row per sample) acquisition query designs.
    measure_index : int, sequence of int, Boolean vector, or None, optional
        Zero-based output selection with the rules of :func:`select_prediction`.
        None (the default) returns every output.

    Returns
    -------
    Prediction
        Query-aligned prediction of the selected outputs, preserving its named
        uncertainty metadata.

    Raises
    ------
    ValueError
        If the predictor returns a malformed batch, or ``measure_index`` is invalid.
    IndexError
        If ``measure_index`` names an output that the prediction does not contain.

    Notes
    -----
    Latent uncertainty describes the underlying fitted function. Response uncertainty
    additionally includes modeled observation noise. An acquisition function ranks designs
    for the next expensive evaluation. A new evaluation reduces the latent uncertainty but
    not the observation noise, so acquisitions use latent uncertainty when it is available.

    Built-in Gaussian process (GP) public predictions default to response uncertainty, and
    the GP provides ``predict_latent`` and ``predict_latent_selected``. The method names are
    the explicit capabilities, so the optional methods do not widen the minimal
    ``PredictionModel`` protocol. A generic model supplies the uncertainty that its own
    ``predict`` contract defines. This function never inspects parameter lists, and a
    predictor exception propagates without a second call.

    A selection lets an acquisition that scores one output skip the work of the other
    outputs. A model without ``predict_latent_selected`` predicts every output, and this
    function then selects the columns with :func:`select_prediction`. Both forms give the
    same selected values when each output is predicted independently, as in the GP.
    """
    if measure_index is not None:
        predict_latent_selected = getattr(model, "predict_latent_selected", None)
        if predict_latent_selected is not None:
            return validate_prediction_batch(
                predict_latent_selected(designs, measure_index), designs.shape[0]
            )
    predict_latent = getattr(model, "predict_latent", None)
    prediction = model.predict(designs) if predict_latent is None else predict_latent(designs)
    prediction = validate_prediction_batch(prediction, designs.shape[0])
    return select_prediction(prediction, measure_index)


def _mean_prediction(model: PredictionModel, designs: FloatArray) -> Prediction:
    """Predict designs for a caller that reads only the means.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor. A model that provides
        ``predict_mean(design_samples, measure_index=None)`` returns its means from it; this
        function calls it without a selection. Other models receive the ordinary
        ``predict`` call.
    designs : ndarray of shape (n_samples, n_dimensions)
        Sample-major (one row per sample) query designs.

    Returns
    -------
    Prediction
        The model's prediction of every output, unchanged. Its standard deviations are
        None after the built-in ``predict_mean``. After ``predict`` they can be present; the
        caller ignores them.

    Notes
    -----
    Behavior. The function only selects the method. It does not validate the result, so
    each caller keeps its own row and width checks and their error messages. A caller
    that reads one output uses :func:`_selected_mean` instead.

    Theory. Uncertainty costs work that a mean-only caller discards. For a Gaussian
    process (GP), the variance step costs about ``2 * n_query * n_train**2`` operations per
    output, and the mean costs about ``n_query * n_train * n_dimensions``. The built-in GP
    provides ``predict_mean``, which skips the variance step and returns the same means.
    The method name is the explicit capability, as for ``predict_latent``. A model that
    provides both methods must return the same means from both.
    """
    predict_mean = getattr(model, "predict_mean", None)
    return model.predict(designs) if predict_mean is None else predict_mean(designs)


def _selected_mean(model: PredictionModel, designs: FloatArray, measure_index: int) -> FloatArray:
    """Return the predicted mean of one output for a caller that reads only that mean.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor. The function uses its fastest selected-mean capability and
        passes the selection to it: first ``predict_mean(design_samples, measure_index)``,
        then ``predict_selected(design_samples, measure_index)``. A model without either
        receives the ordinary ``predict`` call, and the function keeps the requested column.
    designs : ndarray of shape (n_samples, n_dimensions)
        Sample-major (one row per sample) query designs.
    measure_index : int
        Nonnegative zero-based output column.

    Returns
    -------
    ndarray of shape (n_samples,)
        Finite predicted means of output ``measure_index``, one per design row.

    Raises
    ------
    ValueError
        If the model does not return one finite row per design, or a selected-output
        capability does not return exactly one column.
    IndexError
        If ``measure_index`` is negative or names an output that the model does not have.

    Notes
    -----
    Behavior. A model with one of the two capabilities computes only the requested
    output. The other outputs are not predicted and not validated, so they cannot raise.
    All three paths give the same means: a model that provides a capability must return
    the same means as ``predict``. Every path raises ``IndexError`` for a negative index,
    as :func:`select_prediction` does. Plain NumPy indexing would instead select an
    output from the end.

    Theory. ``predict_mean`` comes first, because it also skips the uncertainty step. For
    a Gaussian process (GP), that step costs about ``n_train`` times more than the mean
    step. ``predict_selected`` still skips the other outputs of a model without
    ``predict_mean``.
    """
    if measure_index < 0:
        raise IndexError("measure_index contains an unavailable output column")
    predict_mean = getattr(model, "predict_mean", None)
    predict_selected = getattr(model, "predict_selected", None)
    if predict_mean is not None:
        selected = predict_mean(designs, measure_index)
    elif predict_selected is not None:
        selected = predict_selected(designs, measure_index)
    else:
        prediction = validate_prediction_batch(model.predict(designs), designs.shape[0])
        selected = select_prediction(prediction, measure_index)
    return validate_prediction_batch(selected, designs.shape[0], 1).mean[:, 0]


class TrainableModel(PredictionModel, Protocol):
    """Prediction capability with paired-data fitting.

    A Python Protocol specifies the fitting and prediction methods without requiring
    inheritance. Matching the required members is called structural typing.
    Paired data keeps each design and its observed response in corresponding rows.
    """

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit paired sample-major designs and responses.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs. Sample-major means one row per sample.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired row-for-row with ``design_samples``.

        Returns
        -------
        Self
            The fitted model instance.
        """
        ...


class RetainedPredictionModel(PredictionModel, Protocol):
    """Prediction capability with readable accepted training observations.

    A Python Protocol specifies readable training arrays and prediction methods without
    requiring inheritance. Matching the required members is called structural typing.
    """

    @property
    def design_samples(self) -> FloatArray | None:
        """Return the accepted input designs, or None before fitting.

        No call-time inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions) or None
            Finite training designs that the model accepted, one row per sample.
            None before fitting.
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Return the paired responses, or None before fitting.

        No call-time inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_measures) or None
            Finite training responses aligned with :attr:`design_samples`, one row per
            sample. None before fitting.
        """
        ...


class UpdatingModel(TrainableModel, Protocol):
    """Fitted models supporting appended observations.

    A Python Protocol specifies required methods without requiring inheritance.
    Matching the required members is called structural typing. Updating adds new
    paired observations to the training data.
    """

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and return the updated model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs, one row per sample, with the fitted input width.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses paired row-for-row with ``design_samples``, with the fitted
            output width.

        Returns
        -------
        Self
            The updated model instance.
        """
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
        """Return the fitted input designs, or ``None`` before fitting.

        No call-time inputs.

        Returns
        -------
        ndarray of shape (n_training_samples, n_dimensions) or None
            A copy or stored view of the accepted finite training designs. The array is
            sample-major: one row per sample.
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Return fitted output measures, or ``None`` before fitting.

        No call-time inputs.

        Returns
        -------
        ndarray of shape (n_training_samples, n_measures) or None
            Finite measures paired with :attr:`design_samples`.
        """
        ...

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit the model from paired sample-major training data.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs, one row per sample (sample-major). Rows containing NaN or
            infinite data may be discarded.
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

        Notes
        -----
        New rows with NaN or infinite values may be discarded. Built-in models raise
        ``ValueError`` when no new row is finite, because such an update adds no data.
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
            Means and optional standard deviations of shape ``(n_samples, n_measures)``.
        """
        ...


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
