# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Prediction values and model interfaces shared by the surrogate workflows.

A surrogate is a fitted approximation of an expensive response calculation. The interfaces
are Python protocols: a protocol lists required methods and attributes, and any class that has
them matches, without inheritance from a common model class. This matching is structural
typing. Each workflow requests only the capabilities that it uses, so a custom model needs only
those members:

- :class:`PredictionModel` (``predict``): :func:`predict_measures`,
  ``validate_uncertainty_threshold``.
- :class:`TrainableModel` (adds ``fit``): ``cross_validate``.
- :class:`UpdatingModel` (adds ``update``): the base of :class:`SurrogateModel`.
- :class:`RetainedPredictionModel` (``predict``, ``design_samples``, ``measures``): the
  regional samplers, the candidate strategies, ``find_uncertainty_score``, and
  ``plot_surrogate_boundary``.
- :class:`SurrogateModel` (all of the above): the active-learning trainers and
  ``plot_top_down_iteration_progress``.

All arrays are sample-major: one row per design and one column per coordinate or output
measure. Output selections are zero-based.

A model can also provide optional capability methods: ``predict_selected``,
``predict_latent``, ``predict_latent_selected``, and ``predict_mean``. The method name is the
capability. The workflows never inspect parameter lists, so a wrapped model receives the same
call as the original model. A model that provides a capability must return the same means as
``predict``. The minimal protocols do not require these methods.

Uncertainty has two kinds. Response uncertainty includes the modeled observation noise. Latent
uncertainty describes only the fitted function. An acquisition function ranks designs for the
next expensive evaluation. A new evaluation reduces the latent uncertainty but not the noise,
so acquisition uses latent uncertainty when the model provides it.

Every built-in model family trains on complete cases: it drops each row with a NaN or infinite
value in any design or response column. One mask applies to all outputs, so all outputs share
one set of training rows. A built-in model predicts with the configuration of its last
successful fit; a changed configuration field takes effect at the next ``fit`` or ``update``.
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
    """Signal a completed optimizer run that did not converge."""


def _real_numeric_array(value: ArrayLike, name: str) -> FloatArray:
    """Convert real numeric observations to float64, rejecting complex and nonnumeric values.

    Parameters
    ----------
    value : array_like
        Observations of any shape. NaN and infinite values pass.
    name : str
        Argument name for the error message.

    Returns
    -------
    ndarray of float64
        Array with the shape of ``value``. A float64 input is not copied, so the result can
        share memory with ``value``.

    Raises
    ------
    ValueError
        If ``value`` is complex or has a nonnumeric dtype. NumPy does not count Boolean as
        numeric, so Boolean input is rejected too.

    Notes
    -----
    The complex check comes first, so that the conversion cannot discard imaginary parts.
    """
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric values")
    return np.asarray(raw, dtype=np.float64)


def _column_mean_scale(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute column means and population standard deviations without underflow.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_columns)
        Finite real matrix with at least one row.

    Returns
    -------
    mean : ndarray of shape (n_columns,)
        Column means.
    scale : ndarray of shape (n_columns,)
        Positive population standard deviations (divisor ``n_rows``). An exactly constant
        column gets scale 1, so standardization never divides by zero.

    Notes
    -----
    Each column is divided by its largest magnitude before the mean and the square, and the
    result is multiplied back. Otherwise the squares of a small nonconstant column can underflow
    to zero.
    """
    magnitude = np.max(np.abs(values), axis=0)
    divisor = np.where(magnitude == 0.0, 1.0, magnitude)
    normalized = values / divisor
    mean = np.mean(normalized, axis=0) * divisor
    scale = np.std(normalized, axis=0) * divisor
    return mean, np.where(scale == 0.0, 1.0, scale)


def _matrix(value: FloatArray, name: str) -> FloatArray:
    """Convert a finite vector or matrix to a sample-major matrix.

    Parameters
    ----------
    value : array_like of shape (n_rows,) or (n_rows, n_columns)
        Finite real values. A vector becomes one column.
    name : str
        Argument name for the error message.

    Returns
    -------
    ndarray of float64, shape (n_rows, n_columns)

    Raises
    ------
    ValueError
        If ``value`` is complex, nonnumeric, not one- or two-dimensional, or not finite.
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
    """Keep the paired training rows that are finite in every column (complete cases).

    Parameters
    ----------
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Real training designs.
    measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
        Real responses paired row-for-row with ``design_samples``. A vector becomes one column.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
    responses : ndarray of shape (n_finite, n_measures)
        The kept rows, ``n_finite >= 1``.

    Raises
    ------
    ValueError
        If the arrays are complex or nonnumeric, are not paired sample-major matrices, or no
        row is finite in every column.

    Notes
    -----
    Every model family applies this rule to each fit and update batch, so an update cannot
    report success without adding a finite row.
    """
    x, y, _ = _finite_training_rows(design_samples, measures)
    return x, y


def _finite_training_rows(
    design_samples: FloatArray,
    measures: FloatArray,
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Apply :func:`_training_matrices` and also return the mask of the kept rows.

    Returns
    -------
    designs : ndarray of shape (n_finite, n_dimensions)
    responses : ndarray of shape (n_finite, n_measures)
        New arrays; they never share memory with the inputs.
    valid : ndarray of bool, shape (n_samples,)
        True for each kept input row, so that row-aligned data such as observation weights
        can follow the same rule.

    Raises
    ------
    ValueError
        As stated in :func:`_training_matrices`.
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
        Mask of the kept rows, as :func:`_finite_training_rows` returns it.

    Returns
    -------
    accepted_rows : ndarray of int64, shape (n_accepted,)
        Ascending zero-based indices of the kept rows, in the coordinates of the rows passed to
        the fit. For an update, these are ``[previous accepted rows; new rows as passed]`` (see
        :func:`_appended_training_matrices`).
    discarded_rows : int
        ``n_samples - n_accepted``.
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
        New paired observations. At least one new row must be finite in every column. Rows
        with NaN or infinite values stay in the result; the fit removes them.
    previous_designs, previous_measures : ndarray or None
        Accepted training matrices of the fitted model. If either is None, only the new batch
        is returned.

    Returns
    -------
    tuple of ndarray
        Designs and measures: the previous rows first, then every new row in the order passed.

    Raises
    ------
    ValueError
        If the new batch has no finite row, or its widths differ from the fitted widths.

    Notes
    -----
    The previous rows are finite, so the fit of the combined matrix keeps the same rows as a fit
    of the filtered batch would. Keeping the new rows unfiltered lets the fit record its accepted
    and discarded rows (:func:`_training_row_record`) in the coordinates of the combined matrix.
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
    """Predicted means and optional marginal standard deviations.

    Rows are query designs and columns are output measures. The deviations are marginal: they
    describe each output separately, not correlations between outputs. The record stores
    independent read-only arrays and does not allow field reassignment.

    Parameters
    ----------
    mean : ndarray of shape (n_samples, n_outputs) or (n_samples,)
        Finite predicted means. A vector becomes one output column.
    standard_deviation : ndarray or None, default=None
        Finite nonnegative deviations with the shape of ``mean``. None means that the model did
        not report uncertainty. A zero deviation means a deterministic prediction.
    uncertainty_kind : {"response", "latent"} or None, default=None
        Kind of uncertainty (see the module docstring). None means not named.

    Raises
    ------
    ValueError
        If an array is not finite, the shapes differ, a deviation is negative, or
        ``uncertainty_kind`` is not a supported name. A nonfinite mean raises
        ``"prediction mean is not finite: ..."``, which names the cause and the remedy.

    Notes
    -----
    A finite fitted model gives a nonfinite mean only when the arithmetic leaves the float64
    range (about ``1.8e308``), for example for a polynomial query far from the training data.
    This is outside ordinary engineering magnitudes, so the record raises instead of rescaling.
    Every built-in surrogate builds its result through this record, so every family gives the
    same error.
    """

    mean: FloatArray
    standard_deviation: FloatArray | None = None
    uncertainty_kind: Literal["response", "latent"] | None = None

    def __post_init__(self) -> None:
        # Check finiteness first, so an overflow names its cause and not the array format.
        """Validate the arrays and store sample-major read-only copies."""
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
    """Resolve an output selection to column indices.

    Parameters
    ----------
    measure_index : MeasureSelection
        Selection with the rules of :func:`select_prediction`.
    output_width : int
        Number of output columns of the prediction.

    Returns
    -------
    ndarray of int
        Selected columns. A numeric selection keeps its order and repeats. None and an empty
        numeric sequence give every column; an all-false mask gives none.

    Raises
    ------
    ValueError
        If indices are not finite integers or a mask has the wrong shape.
    IndexError
        If a numeric index is outside ``[0, output_width)``.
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

    A custom surrogate needs only ``predict(samples)``; this function does the selection for it.

    Parameters
    ----------
    prediction : Prediction
        Means and optional standard deviations.
    measure_index : int, sequence of int, Boolean vector, or None, default=None
        Output columns to keep. None or an empty numeric sequence keeps every output. A
        numeric selection keeps its order and repeats. A Boolean vector must have one entry
        per output; an all-false mask keeps zero columns.

    Returns
    -------
    Prediction
        The selected columns of the means and of the deviations, if present, with the same
        ``uncertainty_kind``. None or an empty numeric selection returns ``prediction`` itself.

    Raises
    ------
    ValueError
        If numeric indices are not finite integers, or a Boolean mask is not a vector with one
        entry per output.
    IndexError
        If an index is outside the available outputs.

    Examples
    --------
    >>> import numpy as np
    >>> prediction = Prediction(np.array([[1.0, 2.0, 3.0]]))
    >>> select_prediction(prediction, [2, 0]).mean
    array([[3., 1.]])
    >>> select_prediction(prediction, [False, True, False]).mean
    array([[2.]])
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
    """Require one prediction row per query and, optionally, the declared output width.

    Parameters
    ----------
    prediction : Prediction
        Prediction returned by a model.
    expected_rows : int
        Number of query rows, at least 0.
    expected_columns : int or None, default=None
        Required number of output columns. None skips the column check.

    Returns
    -------
    Prediction
        ``prediction`` itself, unchanged.

    Raises
    ------
    ValueError
        If ``prediction`` is not a :class:`Prediction`, or its mean does not have
        ``expected_rows`` rows or ``expected_columns`` columns.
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
    """Predict all or selected output measures with any surrogate model.

    A model that provides ``predict_selected(design_samples, measure_index)`` computes only the
    selected outputs; the built-in Gaussian-process and scikit-learn models provide it. Other
    models receive ``predict(design_samples)``, and this function selects the columns. Errors
    raised by the model propagate unchanged.

    Parameters
    ----------
    model : PredictionModel
        Fitted surrogate.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Query designs.
    measure_index : int, sequence of int, Boolean vector, or None, default=None
        Output columns to keep, with the rules of :func:`select_prediction`.

    Returns
    -------
    Prediction
        Selected means and optional standard deviations, with ``n_samples`` rows.

    Raises
    ------
    ValueError
        If ``design_samples`` is not a finite real vector or matrix, the model does not return a
        :class:`Prediction` with ``n_samples`` rows, or ``measure_index`` is invalid.
    IndexError
        If ``measure_index`` requests an unavailable output.
    """

    designs = _matrix(design_samples, "design_samples")
    predict_selected = getattr(model, "predict_selected", None)
    if predict_selected is not None:
        return validate_prediction_batch(predict_selected(designs, measure_index), designs.shape[0])
    return select_prediction(
        validate_prediction_batch(model.predict(designs), designs.shape[0]), measure_index
    )


class PredictionModel(Protocol):
    """Minimal capability: finite prediction of query designs."""

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Return one prediction row per design.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs.

        Returns
        -------
        Prediction
            Finite means with ``n_samples`` rows and one column per output, and optional
            nonnegative standard deviations of the same shape.
        """
        ...


def _acquisition_prediction(
    model: PredictionModel,
    designs: FloatArray,
    measure_index: MeasureSelection = None,
) -> Prediction:
    """Predict acquisition designs, with latent uncertainty when the model provides it.

    With a selection, the function calls ``predict_latent_selected(designs, measure_index)`` if
    the model provides it. Otherwise it calls ``predict_latent(designs)`` or, without it,
    ``predict(designs)``, and then selects the columns with :func:`select_prediction`.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated query designs.
    measure_index : MeasureSelection, default=None
        Output selection with the rules of :func:`select_prediction`. None keeps every output.

    Returns
    -------
    Prediction
        Selected outputs of the query rows, with the uncertainty kind that the model named.

    Raises
    ------
    ValueError
        If the model returns a malformed batch, or ``measure_index`` is invalid.
    IndexError
        If ``measure_index`` names an output that the prediction does not contain.

    Notes
    -----
    A generic model supplies the uncertainty that its own ``predict`` defines. A model exception
    propagates without a second call. Selection lets an acquisition that scores one output skip
    the work of the others.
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
    """Predict every output for a caller that reads only the means.

    The function calls ``predict_mean(designs)`` if the model provides it, else ``predict``. It
    does not validate the result, so each caller keeps its own checks and error messages. A
    caller that reads one output uses :func:`_selected_mean`.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor.
    designs : ndarray of shape (n_samples, n_dimensions)
        Query designs.

    Returns
    -------
    Prediction
        The model's prediction, unchanged. Its deviations are None after the built-in
        ``predict_mean``; after ``predict`` they can be present, and the caller ignores them.

    Notes
    -----
    Uncertainty costs work that a mean-only caller discards. For a Gaussian process, the
    variance step costs about ``2 * n_query * n_train**2`` operations per output and the mean
    about ``n_query * n_train * n_dimensions``.
    """
    predict_mean = getattr(model, "predict_mean", None)
    return model.predict(designs) if predict_mean is None else predict_mean(designs)


def _selected_mean(model: PredictionModel, designs: FloatArray, measure_index: int) -> FloatArray:
    """Return the predicted mean of one output for a caller that reads only that mean.

    The function tries ``predict_mean(designs, measure_index)``, then
    ``predict_selected(designs, measure_index)``, then ``predict`` with column selection. The
    first two compute only the requested output, so the other outputs are not predicted and
    cannot raise. ``predict_mean`` comes first because it also skips the uncertainty step.

    Parameters
    ----------
    model : PredictionModel
        Fitted predictor.
    designs : ndarray of shape (n_samples, n_dimensions)
        Query designs.
    measure_index : int
        Zero-based output column, at least 0.

    Returns
    -------
    ndarray of shape (n_samples,)
        Finite predicted means of output ``measure_index``.

    Raises
    ------
    ValueError
        If the model does not return one finite row per design, or a selected-output method
        does not return exactly one column.
    IndexError
        If ``measure_index`` is negative or names an output that the model does not have. A
        negative index raises on every path, as in :func:`select_prediction`, instead of
        counting from the end.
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
    """Prediction capability with fitting on paired designs and responses."""

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit paired designs and responses.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired row-for-row with ``design_samples``.

        Returns
        -------
        Self
            The fitted model.
        """
        ...


class RetainedPredictionModel(PredictionModel, Protocol):
    """Prediction capability with readable accepted training observations."""

    @property
    def design_samples(self) -> FloatArray | None:
        """Accepted finite training designs, or None before fitting.

        Shape (n_samples, n_dimensions).
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Finite training responses paired with :attr:`design_samples`, or None before fitting.

        Shape (n_samples, n_measures).
        """
        ...


class UpdatingModel(TrainableModel, Protocol):
    """Trainable model that accepts appended observations."""

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and return the updated model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs with the fitted input width.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses paired row-for-row with ``design_samples``, with the fitted output width.

        Returns
        -------
        Self
            The updated model.
        """
        ...


@runtime_checkable
class SurrogateModel(UpdatingModel, Protocol):
    """Fitting, prediction, updating, and retained training data for the learning workflows."""

    @property
    def design_samples(self) -> FloatArray | None:
        """Accepted finite training designs, or None before fitting.

        Shape (n_training_samples, n_dimensions). It can be a copy or a stored view.
        """
        ...

    @property
    def measures(self) -> FloatArray | None:
        """Finite training measures paired with :attr:`design_samples`, or None before fitting.

        Shape (n_training_samples, n_measures).
        """
        ...

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit the model to paired training data.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs. Rows with NaN or infinite values may be discarded.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Training responses paired row-for-row with ``design_samples``.

        Returns
        -------
        Self
            The fitted model.
        """
        ...

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append compatible observations and refit the model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs with the fitted input width. Rows with NaN or infinite values
            may be discarded.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New responses with the fitted output width.

        Returns
        -------
        Self
            The refitted model.

        Raises
        ------
        ValueError
            Built-in models raise if no new row is finite, because the update adds no data.
        """
        ...

    def predict(self, design_samples: FloatArray) -> Prediction:
        """Predict output means and optional marginal standard deviations.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs with the fitted input width.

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
