"""Validate learning inputs and normalize mapping outputs without console output.

Preserve absent channels as None and pair available response rows with design rows.
Shared checks apply the same dimensions and box-membership rules across learning workflows.
Regression responses must be finite. Classification and calibration truth can retain signed
infinite signals through an explicit scope option. NaN always raises an error.

A response channel is one available response group, such as performance or physical
feasibility.
Finiteness means values contain neither NaN (not a number) nor infinity.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from designopt.core import BottomUpMapping, MappingResult
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.surrogate.model_protocols import RetainedPredictionModel, _real_numeric_array


class BoxSamplingFunction(Protocol):
    """Generate sample-major points in an axis-aligned design box.

    Sample-major means one row per design. The box has sides parallel to coordinate
    axes.
    A Python Protocol specifies the required call interface without requiring
    inheritance. Matching it by available methods is structural typing.
    """

    def __call__(
        self,
        design_space: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray:
        """Return the requested finite in-box design batch.

        Parameters
        ----------
        design_space : Box
            Inclusive design domain.
        number_samples : int
            Requested positive row count.
        rng : numpy.random.Generator
            Caller-owned random source.
        **options : object
            Scoped sampler-specific controls.

        Returns
        -------
        ndarray of shape (number_samples, design_space.dimension)
            Finite sample-major designs within the box.

        Notes
        -----
        The caller supplies the random generator and controls its initial state.
        Sample-major means one row per design and one column per coordinate.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class BottomUpEvaluation(ImmutableArrayRecord):
    """Retain validated outputs from one bottom-up mapping evaluation.

    Parameters
    ----------
    performance, physical_feasibility : ndarray or None
        Available real response matrices, shaped (n_samples, n_outputs), without NaN.
        Regression workflows also require finite values. Label and calibration
        workflows can retain signed infinite physical-response signals.
        None preserves an unavailable channel; it does not mean a zero response.
    metadata : object, optional
        Collaborator evidence. Ordinary array/container evidence is snapshotted;
        opaque collaborator objects retain identity under value equality.

    Notes
    -----
    A channel is one response group. Metadata is additional data returned by the
    evaluator.
    Ordinary containers include arrays, dictionaries, lists, and tuples. Custom objects
    retain their original identity when equality is checked.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    metadata: object | None = None


def _use_performance(measure_choice: str | int) -> bool:
    """Resolve a measure selector: True selects performance, False physical feasibility."""

    if isinstance(measure_choice, bool):
        raise ValueError("measure_choice must select performance or physical feasibility")
    if isinstance(measure_choice, (int, np.integer)):
        if int(measure_choice) not in (1, 2):
            raise ValueError("numeric measure_choice must be one or two")
        return int(measure_choice) == 1
    normalized = str(measure_choice).casefold().replace("-", "").replace("_", "")
    if normalized in {"performance", "solution"}:
        return True
    if normalized == "physicalfeasibility":
        return False
    raise ValueError("measure_choice must be 'performance' or 'physical-feasibility'")


def _as_optional_measure(
    value: object, rows: int, name: str, *, allow_infinite: bool = False
) -> FloatArray | None:
    """Normalize an optional measure matrix while retaining ``None`` as unavailable.

    A response vector becomes a matrix with one output column. That added axis has
    length one, called a singleton dimension.
    The default rejects every nonfinite value. The scoped truth mode retains signed
    infinities while rejecting NaN because NaN cannot determine an engineering label.
    """
    if value is None:
        return None
    array = _real_numeric_array(value, name=name)
    if array.ndim == 1:
        array = array[:, None]
    invalid_values = np.isnan(array) if allow_infinite else ~np.isfinite(array)
    if array.ndim != 2 or array.shape[0] != rows or np.any(invalid_values):
        requirement = (
            "real sample-major matrix without NaN"
            if allow_infinite
            else "finite sample-major matrix"
        )
        raise ValueError(f"{name} must be a {requirement}")
    return array


def _evaluate_bottom_up(
    mapping: BottomUpMapping | Callable[[FloatArray], object],
    designs: FloatArray,
    *,
    allow_infinite: bool = False,
) -> BottomUpEvaluation:
    """Normalize built-in mapping outputs and callable response batches.

    Parameters
    ----------
    mapping : BottomUpMapping or callable
        A response-capable mapping, or callable returning MappingResult, a
        (performance, physical_feasibility[, metadata]) tuple, or performance only.
    designs : ndarray of shape (n_samples, n_dimensions)
        Finite designs already validated by the workflow.
    allow_infinite : bool, default=False
        Retain signed infinite physical responses for classification labels or
        calibration truth. Regression-training callers keep the finite default.

    Returns
    -------
    BottomUpEvaluation
        Sample-major available channels with one row per design. Values are finite
        unless allow_infinite is true; NaN always raises an error. Vector responses
        become one column; None preserves an unavailable channel.

    Raises
    ------
    ValueError
        If tuple structure, numeric type, row alignment, NaN, or the scoped
        finiteness requirement is invalid.

    Notes
    -----
    A callable is a function or object that supports a function call.
    Each response channel is a response group, such as performance or physical
    feasibility.
    """

    raw = mapping.response(designs) if hasattr(mapping, "response") else mapping(designs)
    performance_value: object
    physical_value: object
    metadata: object
    if isinstance(raw, MappingResult):
        performance_value = raw.performance
        physical_value = raw.physical_feasibility
        metadata = raw.metadata
    elif isinstance(raw, tuple):
        if len(raw) not in (2, 3):
            raise ValueError("bottom-up mapping tuples must contain two or three values")
        performance_value, physical_value = raw[:2]
        metadata = raw[2] if len(raw) == 3 else None
    else:
        performance_value, physical_value, metadata = raw, None, None
    return BottomUpEvaluation(
        _as_optional_measure(
            performance_value, designs.shape[0], "performance", allow_infinite=allow_infinite
        ),
        _as_optional_measure(
            physical_value, designs.shape[0], "physical_feasibility", allow_infinite=allow_infinite
        ),
        metadata,
    )


def _chosen_measure(evaluation: BottomUpEvaluation, use_performance: bool) -> FloatArray:
    """Select the requested performance or physical response matrix from a bottom-up evaluation."""
    chosen = evaluation.performance if use_performance else evaluation.physical_feasibility
    if chosen is None:
        name = "performance" if use_performance else "physical-feasibility"
        raise ValueError(f"bottom-up mapping did not return the selected {name} measures")
    return chosen


def _validate_box_sample(
    sample: object,
    design_space: Box,
    *,
    expected_rows: int | None = None,
) -> FloatArray:
    """Validate design rows against the requested box dimensions and inclusive bounds.

    Parameters
    ----------
    sample : array_like
        Nonempty real numeric design matrix with one row per sample.
    design_space : Box
        Inclusive domain and required design width.
    expected_rows : int, optional
        Required sampler row count. Omission permits any positive count.

    Returns
    -------
    ndarray of shape (n_samples, design_space.dimension)
        Validated float64 designs.

    Raises
    ------
    ValueError
        If numeric type, shape, row count, finiteness or membership is invalid.

    Notes
    -----
    The box rules require the requested coordinate count and membership in every
    inclusive coordinate interval.
    Float64 is NumPy storage using 64 bits per floating-point value.
    """
    designs = _real_numeric_array(sample, name="sampling designs")
    if (
        designs.ndim != 2
        or designs.shape[1] != design_space.dimension
        or designs.shape[0] == 0
        or (expected_rows is not None and designs.shape[0] != expected_rows)
        or np.any(~np.isfinite(designs))
        or not np.all(design_space.classify(designs)[0])
    ):
        raise ValueError("sampling function returned invalid or out-of-bounds designs")
    return designs


def _existing_rows(proposed: FloatArray, existing: FloatArray) -> np.ndarray:
    """Mark exact repeated designs without allocating an all-pairs comparison.

    Notes
    -----
    Represent each finite row as a row key and test membership in the retained design
    set. Exact matching avoids allocating a candidate-by-training comparison tensor.

    Each row key represents one coordinate tuple. Set membership identifies exact
    duplicates without comparing every pair of rows.
    The comparison tensor would store a candidate-by-training-by-coordinate array.
    """
    known = {tuple(row) for row in existing}
    return np.asarray([tuple(row) in known for row in proposed], dtype=np.bool_)


def _stable_unique_rows(values: FloatArray) -> FloatArray:
    """Keep first occurrences of exactly duplicated sample rows in their original order.

    Notes
    -----
    Select the first index for each exact row value and restore original index order.
    """
    _, indices = np.unique(values, axis=0, return_index=True)
    return values[np.sort(indices)]


def _validated_evaluation_ledger(value: object, design_space: Box) -> FloatArray:
    """Read prior evaluation coordinates without inventing response data.

    None starts an empty ledger. Exact finite coordinate rows identify known designs;
    nearby coordinates remain distinct. The ledger can retain rows removed by fitting.
    Historical coordinates can lie outside the current proposal box. The box supplies
    only the required coordinate width, so narrowed proposal bounds retain prior evidence.
    """
    if value is None:
        return np.empty((0, design_space.dimension), dtype=np.float64)
    rows = _real_numeric_array(value, "initial_evaluation_ledger")
    if rows.ndim != 2 or rows.shape[1] != design_space.dimension or np.any(~np.isfinite(rows)):
        raise ValueError(
            "initial_evaluation_ledger must contain finite design rows of matching width"
        )
    return _stable_unique_rows(rows)


def _eligible_evaluation_rows(
    proposed: FloatArray,
    known: FloatArray,
    allow_repeats: bool,
) -> FloatArray:
    """Keep eligible observations before expensive evaluation.

    Suppress within-batch duplicates and known rows unless repeats are enabled.
    Enabling repeats retains every proposed observation, including its ordering.
    A coordinate ledger has no measurements and cannot supply a surrogate fit.
    """
    if allow_repeats:
        return proposed.copy()
    unique = _stable_unique_rows(proposed)
    return np.asarray(unique[~_existing_rows(unique, known)], dtype=np.float64)


def _initial_novel_sample(
    sampler: BoxSamplingFunction,
    region: Box,
    count: int,
    generator: np.random.Generator,
    options: Mapping[str, object] | None,
    known: FloatArray,
    allow_repeats: bool,
) -> FloatArray:
    """Return the first eligible initial batch after at most three proposals.

    Validate sampler rows before filtering. A partial novel batch is sufficient.
    Return an empty sample matrix after exhaustion. Sampling performs no physical
    evaluation; skipped coordinates consume no expensive-evaluation budget.
    """
    for _ in range(3):
        proposals = _validate_box_sample(
            sampler(region, count, generator, **dict(options or {})),
            region,
            expected_rows=count,
        )
        selected = _eligible_evaluation_rows(proposals, known, allow_repeats)
        if selected.shape[0]:
            return selected
    return np.empty((0, region.dimension), dtype=np.float64)


def _evaluation_limit(value: int | None, *, name: str = "max_evaluations") -> int | float:
    """Validate a hard current run row or fit budget; None is unlimited.

    The budget is a maximum count of newly evaluated rows or model fits in the current
    run.
    """
    if value is None:
        return np.inf
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return value


def _model_training_data(model: RetainedPredictionModel) -> tuple[FloatArray, FloatArray]:
    """Read aligned finite retained observations from a fitted predictor.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted predictor with readable accepted designs and measures.

    Returns
    -------
    tuple of ndarray
        Independent (designs, measures) matrices with matching nonzero row count.
        A retained response vector becomes one output column.

    Raises
    ------
    ValueError
        If observations are unavailable, nonnumeric, empty, NaN or infinite or unpaired.

    Notes
    -----
    Read the public retained arrays, validate their dimensions and finite row pairing,
    and copy them so validation does not mutate the model.
    """
    designs = model.design_samples
    measures = model.measures
    if designs is None or measures is None:
        raise ValueError("initial_model must contain fitted training data")
    x = _real_numeric_array(designs, "design_samples")
    y = _real_numeric_array(measures, "measures")
    if y.ndim == 1:
        y = y[:, None]
    if (
        x.ndim != 2
        or x.shape[0] == 0
        or y.ndim != 2
        or y.shape[0] != x.shape[0]
        or np.any(~np.isfinite(x))
        or np.any(~np.isfinite(y))
    ):
        raise ValueError("initial_model training data must be finite aligned matrices")
    return x.copy(), y.copy()
