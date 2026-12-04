# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sample, evaluate, and classify two-variable projections for plots and X-Ray sessions.

A projection of a pair ``(i, j)`` shows how the design classes change over the whole design space
in coordinates ``i`` and ``j``, while every other coordinate stays inside the solution box. Its
sampling box therefore takes the design-space bounds in ``i`` and ``j`` and the solution-box
bounds elsewhere (:func:`projection_box`). :func:`evaluate_projection_pair` holds the one
projection contract that :func:`designoptpy.sso.plotting.evaluate_selective_projection` and the
X-Ray session use.

The performance active mask disables selected performance columns. It replaces inactive finite
deficits with negative infinity, the neutral value, in a copy that feeds the labels, scores, and
violation indices. The returned evaluation keeps the raw deficits, so the margin of a disabled
requirement stays available for inspection. Physical feasibility is mandatory: every physical
feasibility column takes part in the feasibility label. That label needs no score, so a deficit
scoring policy applies to the performance deficits only.

A row is model rejected when one of its deficits is positive infinity, the evaluator rejection
signal. ``FastForwardEvaluator``, for example, rejects a surrogate prediction outside its trusted
range this way. The mask keeps positive infinity, so it cannot hide a rejection. A rejected row
has no violation index, because its model result is unavailable rather than a finite violation.

Each bad row gets a marker: the violated performance column that colors it. The worst criterion
selects the largest active deficit. The random criterion draws one violated active column from a
marker stream that :func:`marker_generator` derives from the run generator. The sampling
generator serves only the sampler, so marker draws never change the samples.

Evaluation runs in bounded batches, which limit the temporary arrays of the library. The known
numeric metadata arrays (``KNOWN_NUMERIC_ARRAYS``) are concatenated in sample order. Only these
arrays have a defined concatenation rule, so the complete metadata of every batch also stays, in
batch order. The batch size therefore never removes evidence. Every
row must be evaluated independently: an evaluator whose result for one row depends on the other
rows of its batch can give results that depend on the batch size.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import (
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    RequirementSpace,
)
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    read_only_array,
    snapshot_value,
)
from designoptpy.core.geometry import Box

from ._xray_types import XRayEvaluationCancelledError
from .evaluation import evaluate, label_evaluation

KNOWN_NUMERIC_ARRAYS = (
    "performance_measure",
    "physical_feasibility_measure",
    "performance_prediction_range_valid",
    "physical_prediction_range_valid",
    "performance_normalization_factor",
    "physical_feasibility_normalization_factor",
)


@dataclass(frozen=True, slots=True, eq=False)
class QoiMaskEvaluator(ImmutableArrayRecord):
    """Evaluator adapter that disables inactive quantity of interest (QoI) deficit columns.

    The X-Ray optimizer sees only deficits, so it applies the active mask inside the evaluator
    through :meth:`designoptpy.sso.xray.XRayDomain.effective_evaluator`. Projections do not use this
    adapter; they keep the raw deficits and mask only their labels (see the module docstring).

    Attributes
    ----------
    evaluator : DesignEvaluator
        Wrapped evaluator. It stays owned by the caller. The adapter does not infer or change
        its measure limits.
    active : numpy.ndarray
        Boolean mask with one entry per performance deficit column, in declaration order. An empty
        mask leaves the evaluation unchanged.
    """

    evaluator: DesignEvaluator = field(metadata={"immutable": "opaque"})
    active: np.ndarray

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Evaluate ``samples`` and disable the inactive performance columns.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Finite real designs, one sample per row, passed unchanged to the wrapped evaluator.

        Returns
        -------
        DesignEvaluation
            A copy of the performance deficits in which inactive columns hold negative infinity,
            except entries that were positive infinity. Physical feasibility deficits and metadata
            are those of the wrapped evaluator.

        Raises
        ------
        ValueError
            The mask is not empty and its length differs from the number of performance deficit
            columns.
        """
        result = evaluate(self.evaluator, samples)
        if self.active.size == 0:
            return result
        if result.performance_deficit.shape[1] != self.active.size:
            raise ValueError("QOI schema must match evaluator performance deficit columns")
        performance = result.performance_deficit.copy()
        rejected_entries = np.isposinf(performance)
        performance[:, np.flatnonzero(~self.active)] = -np.inf
        performance[rejected_entries] = np.inf
        return DesignEvaluation(performance, result.physical_feasibility_deficit, result.metadata)


def evaluate_projection_batches(
    evaluator: DesignEvaluator | Callable[..., object],
    samples: np.ndarray,
    *,
    batch_size: int,
    admit_arrays: Callable[[Mapping[str, tuple[int, np.dtype[Any]]]], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> DesignEvaluation:
    """Evaluate sample rows in bounded batches and combine the aligned results.

    The known numeric metadata arrays (performance and physical feasibility measures,
    prediction-range masks, and normalization factors) must keep their column count and data type
    over all batches. A normalization factor is broadcast to the sample rows, and a
    prediction-range mask is stored as one column.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)``, or a function that accepts the same matrix.
    samples : numpy.ndarray, shape (n_samples, n_variables)
        Finite real designs, one sample per row, with ``n_samples >= 1``.
    batch_size : int
        Largest number of rows of one evaluator call, at least 1.
    admit_arrays : callable or None, default=None
        Called with ``{array name: (column count, data type)}`` for each batch, before its arrays
        are kept. It can raise to reject the batch. The X-Ray session uses it for its memory
        estimate and to reject a layout change. None admits every layout.
    cancel_requested : callable or None, default=None
        Function without arguments that returns True to stop before the next batch. None never
        cancels.

    Returns
    -------
    DesignEvaluation
        Deficits with ``n_samples`` rows in sample order. With one batch, the metadata keeps the
        evaluator representation: a mapping or a data class gets read-only copies of the known
        numeric arrays, and another object is returned unchanged, so its arrays can stay writable.
        With several batches, the metadata is a dictionary of the concatenated known arrays (new
        arrays), ``chunk_lengths`` (the rows of each batch), and ``batch_metadata``: the complete
        metadata of each batch, in batch order. Each batch before the last is a read-only
        snapshot (see :func:`designoptpy.core.arrays.snapshot_value`) taken before the next
        evaluator call, so an evaluator that reuses one output buffer cannot change an earlier
        batch.

    Raises
    ------
    ValueError
        Deficit widths, array layouts, or array availability change between batches, or a known
        array is not real or does not align with the sample rows.
    XRayEvaluationCancelledError
        ``cancel_requested`` returns True before a batch.
    """
    pieces: list[DesignEvaluation] = []
    raw: dict[str, list[np.ndarray | None]] = {name: [] for name in KNOWN_NUMERIC_ARRAYS}
    expected_widths: tuple[int, int] | None = None
    expected_schema: dict[str, tuple[int, np.dtype[Any]]] | None = None
    for start in range(0, len(samples), batch_size):
        _raise_if_cancelled(cancel_requested)
        chunk = samples[start : start + batch_size]
        result = evaluate(evaluator, chunk)
        widths = (result.performance_deficit.shape[1], result.physical_feasibility_deficit.shape[1])
        metadata = result.metadata
        if start + batch_size < len(samples):
            # A later evaluator call can reuse a buffer of this result, so the metadata of
            # every batch but the last becomes an owned snapshot before that call.
            metadata = _owned_batch_metadata(metadata)
        if expected_widths is not None and widths != expected_widths:
            raise ValueError("projection batch deficit schema must remain consistent")
        expected_widths = widths
        schema = {
            "performance_deficit": (widths[0], result.performance_deficit.dtype),
            "physical_feasibility_deficit": (
                widths[1],
                result.physical_feasibility_deficit.dtype,
            ),
        }
        chunk_raw: dict[str, np.ndarray | None] = {}
        for name in raw:
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is None:
                chunk_raw[name] = None
                continue
            array = np.asarray(value)
            if array.dtype.kind not in "biuf":
                raise ValueError(f"projection batch {name} must contain real numeric values")
            if "normalization_factor" in name:
                width = (
                    array.shape[-1]
                    if array.ndim
                    else (widths[1] if name.startswith("physical") else widths[0])
                )
                array = np.broadcast_to(array, (len(chunk), width))
            if array.ndim == 1 and name.endswith("range_valid"):
                array = array[:, None]
            if array.ndim != 2 or array.shape[0] != len(chunk):
                raise ValueError(f"projection batch {name} must align with sample rows")
            chunk_raw[name] = array
            schema[name] = (array.shape[1], array.dtype)
        if expected_schema is not None and schema != expected_schema:
            raise ValueError("projection batch numeric array schema must remain consistent")
        expected_schema = schema
        if admit_arrays is not None:
            admit_arrays(schema)
        owned_raw = {
            name: None if value is None else read_only_array(value)
            for name, value in chunk_raw.items()
        }
        for name, value in owned_raw.items():
            raw[name].append(value)
        if isinstance(metadata, Mapping):
            normalized_metadata: object = {
                **metadata,
                **{name: value for name, value in owned_raw.items() if value is not None},
            }
        elif is_dataclass(metadata) and not isinstance(metadata, type):
            declared = {item.name for item in fields(metadata)}
            normalized_metadata = replace(
                metadata,
                **{
                    name: value
                    for name, value in owned_raw.items()
                    if name in declared and value is not None
                },
            )
        else:
            normalized_metadata = metadata
        pieces.append(
            DesignEvaluation(
                result.performance_deficit,
                result.physical_feasibility_deficit,
                normalized_metadata,
            )
        )
    if len(pieces) == 1:
        return pieces[0]
    metadata_result: dict[str, object] = {}
    for name, values in raw.items():
        if all(value is None for value in values):
            continue
        if any(value is None for value in values):
            raise ValueError(f"projection batch {name} availability must remain consistent")
        array_widths = {value.shape[1] for value in values if value is not None}
        if len(array_widths) != 1:
            raise ValueError(f"projection batch {name} schema must remain consistent")
        metadata_result[name] = np.concatenate([value for value in values if value is not None])
    metadata_result["chunk_lengths"] = tuple(piece.performance_deficit.shape[0] for piece in pieces)
    metadata_result["batch_metadata"] = tuple(piece.metadata for piece in pieces)
    return DesignEvaluation(
        np.concatenate([piece.performance_deficit for piece in pieces]),
        np.concatenate([piece.physical_feasibility_deficit for piece in pieces]),
        metadata_result,
    )


def _owned_batch_metadata(metadata: object) -> object:
    """Return a read-only snapshot of the metadata of one evaluator batch.

    A data class gets a copy whose initialized fields are snapshots. Other metadata goes through
    :func:`designoptpy.core.arrays.snapshot_value`: mappings and arrays become read-only copies, and
    unsupported objects keep their identity.
    """
    if is_dataclass(metadata) and not isinstance(metadata, type):
        return replace(
            metadata,
            **{
                item.name: snapshot_value(getattr(metadata, item.name))
                for item in fields(metadata)
                if item.init
            },
        )
    return snapshot_value(metadata)


class ProjectionPairEvaluation(NamedTuple):
    """Samples, evaluation, and row diagnostics of one projection pair.

    Every array has one entry or one row per sample, except ``performance_active``, which has one
    entry per performance deficit column. ``evaluation`` holds the raw deficits.
    ``requirement_violated`` is the one-based marker column of each bad row (see the module
    docstring); zero marks a good or a model-rejected row.
    """

    samples: FloatArray
    evaluation: DesignEvaluation
    score: FloatArray
    is_good: BoolArray
    is_feasible: BoolArray
    requirement_violated: IntArray
    model_rejected: BoolArray
    performance_active: BoolArray


def projection_samples(
    solution_box: Box,
    design_space: Box,
    pair: tuple[int, int],
    number_samples: int,
    rng: np.random.Generator,
    *,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
) -> FloatArray:
    """Draw the full-dimensional rows of one two-variable projection.

    The rows lie inside :func:`projection_box`. This is the sampling step of
    :func:`evaluate_projection_pair`.

    Parameters
    ----------
    solution_box : Box
        Finite box that bounds every coordinate outside ``pair``.
    design_space : Box
        Finite box of the same dimension that bounds the two ``pair`` coordinates.
    pair : tuple[int, int]
        Two distinct zero-based coordinate indices.
    number_samples : int
        Number of rows, at least 1.
    rng : numpy.random.Generator
        Generator of the default or custom sampler. Sampling advances it.
    sampling_method : callable or None, default=None
        Custom sampler, called as
        ``sampling_method(projection_box, number_samples, rng, **sampling_options)``. It returns a
        finite real ``(number_samples, n_variables)`` array inside the projection box. None
        selects uniform sampling.
    sampling_options : Mapping[str, object] or None, default=None
        Keywords passed unchanged to ``sampling_method``.

    Returns
    -------
    FloatArray, shape (number_samples, n_variables)
        New rows, owned by the caller. The rows of a custom sampler are copied, because a sampler
        can return one output buffer and fill it again at its next call.

    Raises
    ------
    ValueError
        ``sampling_options`` holds an entry and ``sampling_method`` is None, checked before any
        draw, so ``rng`` does not advance. The uniform sampler takes no keywords, so the function
        rejects options instead of ignoring them. Also raised when a custom sampler returns a wrong
        shape, nonfinite values, or rows outside the projection box.
    """
    if sampling_method is None and sampling_options:
        raise ValueError("sampling_options requires sampling_method")
    bounds = projection_box(solution_box, design_space, pair)
    if sampling_method is None:
        return rng.uniform(bounds.lower, bounds.upper, (number_samples, design_space.dimension))
    samples = as_float_array(
        sampling_method(bounds, number_samples, rng, **dict(sampling_options or {})),
        name="sampling_method samples",
        ndim=2,
    ).copy()
    if samples.shape != (number_samples, design_space.dimension) or np.any(~np.isfinite(samples)):
        raise ValueError("sampling_method must return the requested finite sample-major array")
    if np.any(samples < bounds.lower) or np.any(samples > bounds.upper):
        raise ValueError("sampling_method samples must lie within projection bounds")
    return samples


def marker_generator(generator: np.random.Generator) -> np.random.Generator:
    """Return the marker stream of a projection run, without advancing ``generator``.

    The function draws one seed from a copy of ``generator`` and starts a new generator from it.
    Equal bit states give equal marker streams, so the stream is reproducible from a recorded
    ``initial_rng_state``. Callers derive it before the first sample draw.

    Parameters
    ----------
    generator : numpy.random.Generator
        Run generator, usually the sampling generator before its first draw. Its state is copied,
        not changed.

    Returns
    -------
    numpy.random.Generator
        New generator for the random marker criterion. Its seed is an integer in
        ``[0, 2**63 - 1]``.

    Notes
    -----
    The marker draws visit the rows of the pairs in pair order in every evaluation mode, so
    ``batch_across_pairs`` does not change them. Limit: a seed derived from the sampling stream
    does not prove statistical independence from the samples.
    """
    seed = int(copy.deepcopy(generator).integers(0, np.iinfo(np.int64).max, endpoint=True))
    return np.random.default_rng(seed)


def projection_box(solution_box: Box, design_space: Box, pair: tuple[int, int]) -> Box:
    """Return the sampling box of one two-variable projection (see the module docstring).

    An edit of the solution-box bounds of a coordinate in ``pair`` leaves this box unchanged.

    Parameters
    ----------
    solution_box : Box
        Finite box that bounds every coordinate outside ``pair``.
    design_space : Box
        Finite box of the same dimension that bounds the two ``pair`` coordinates.
    pair : tuple[int, int]
        Two distinct zero-based coordinate indices shown on the axes.

    Returns
    -------
    Box
        Design-space bounds in the two ``pair`` coordinates and solution-box bounds elsewhere.
    """
    lower = solution_box.lower.copy()
    upper = solution_box.upper.copy()
    lower[list(pair)] = design_space.lower[list(pair)]
    upper[list(pair)] = design_space.upper[list(pair)]
    return Box(lower, upper)


def evaluate_projection_pair(
    evaluator: DesignEvaluator | Callable[..., object],
    solution_box: Box,
    design_space: Box,
    pair: tuple[int, int],
    number_samples: int,
    rng: np.random.Generator,
    *,
    marker_rng: np.random.Generator,
    batch_size: int,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    performance_active: ArrayLike | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    admit_arrays: Callable[[Mapping[str, tuple[int, np.dtype[Any]]]], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> ProjectionPairEvaluation:
    """Sample, evaluate, and classify one two-variable projection.

    The function draws the rows with :func:`projection_samples`, evaluates them with
    :func:`evaluate_projection_batches`, and labels them with
    :func:`classify_projection_evaluation`. The module docstring describes the active mask, model
    rejection, and the markers.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)``, or a function that accepts one sample per row.
    solution_box, design_space : Box
        Finite boxes of equal dimension; see :func:`projection_box`.
    pair : tuple[int, int]
        Two distinct zero-based coordinate indices of the projection axes.
    number_samples : int
        Number of full-dimensional rows, at least 1.
    rng : numpy.random.Generator
        Generator of the sampler only. Sampling advances it.
    marker_rng : numpy.random.Generator
        Marker stream of the run (see :func:`marker_generator`).
    batch_size : int
        Largest number of rows of one evaluator call, at least 1.
    sampling_method, sampling_options
        Custom sampler and its keywords; see :func:`projection_samples`.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule that combines good performance and physical feasibility into the acceptable and
        useful labels.
    performance_active : array-like of bool or None, default=None
        Boolean vector with one entry per performance deficit column. None activates every column.
    performance_scoring : DeficitScoringPolicy or None, default=None
        Performance-deficit weights and scoring functions. None selects the default policy.
    marker_colors_criterion : {"worst", "random"}, default="worst"
        Rule that selects the marker column of each bad row.
    admit_arrays, cancel_requested : callable or None, default=None
        Passed to :func:`evaluate_projection_batches`.

    Returns
    -------
    ProjectionPairEvaluation
        Samples, the evaluation with the raw deficits, scores, labels, marker columns, the
        model-rejection mask, and the validated active mask.

    Raises
    ------
    ValueError
        ``sampling_options`` is given without ``sampling_method`` (before any draw or evaluator
        call), a custom sampler returns invalid rows, or the active mask is not a Boolean vector of
        the deficit width.
    XRayEvaluationCancelledError
        Cancellation is requested before an evaluation batch.
    """
    samples = projection_samples(
        solution_box,
        design_space,
        pair,
        number_samples,
        rng,
        sampling_method=sampling_method,
        sampling_options=sampling_options,
    )
    evaluation = evaluate_projection_batches(
        evaluator,
        samples,
        batch_size=batch_size,
        admit_arrays=admit_arrays,
        cancel_requested=cancel_requested,
    )
    return classify_projection_evaluation(
        samples,
        evaluation,
        marker_rng,
        requirement_space=requirement_space,
        performance_active=performance_active,
        performance_scoring=performance_scoring,
        marker_colors_criterion=marker_colors_criterion,
    )


def classify_projection_evaluation(
    samples: FloatArray,
    evaluation: DesignEvaluation,
    marker_rng: np.random.Generator,
    *,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    performance_active: ArrayLike | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
) -> ProjectionPairEvaluation:
    """Label evaluated design rows, without sampling or evaluating a model.

    The module docstring describes the active mask, model rejection, and the markers.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs aligned with ``evaluation``. Zero rows are supported.
    evaluation : DesignEvaluation
        Raw deficits and optional metadata.
    marker_rng : numpy.random.Generator
        Marker stream of the run (see :func:`marker_generator`). Only the random criterion draws
        from it: one value for each bad row, in row order.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule that combines the performance and physical feasibility labels.
    performance_active : array-like of bool or None, default=None
        Enabled performance columns. None enables every column.
    performance_scoring : DeficitScoringPolicy or None, default=None
        Performance ranking policy. None uses the default policy.
    marker_colors_criterion : {"worst", "random"}, default="worst"
        Rule that selects the marker column of each bad row that is not model rejected.

    Returns
    -------
    ProjectionPairEvaluation
        The given designs and evaluation with aligned labels, scores, and marker columns.

    Raises
    ------
    ValueError
        ``performance_active`` is not a Boolean vector of the performance deficit width.
    """

    performance = np.asarray(evaluation.performance_deficit, dtype=np.float64)
    physical = np.asarray(evaluation.physical_feasibility_deficit, dtype=np.float64)
    model_rejected = evaluation.model_rejected.copy()
    performance_mask = _active_requirement_mask(
        performance_active, performance.shape[1], "performance_active"
    )
    active_performance = performance.copy()
    active_performance[(~performance_mask) & (performance != np.inf)] = -np.inf
    labels = label_evaluation(
        DesignEvaluation(active_performance, physical),
        requirement_space,
        performance_scoring=performance_scoring,
    )

    requirement_violated = np.zeros(samples.shape[0], dtype=np.int64)
    bad_indices = np.flatnonzero(~labels.is_good_performance)
    if bad_indices.size:
        if marker_colors_criterion == "worst":
            requirement_violated[bad_indices] = (
                np.argmax(active_performance[bad_indices], axis=1) + 1
            )
        else:
            # One uniform integer draw per bad row selects one of its violated requirements. The
            # draws give the same values in the same order as one marker_rng.choice call per
            # row, so seeded marker colors do not depend on this array form. A bad row has at
            # least one violated requirement.
            violated = active_performance[bad_indices] > 0.0
            pick = marker_rng.integers(0, np.count_nonzero(violated, axis=1))
            # The selected requirement is the first column whose running count of violated
            # columns exceeds the drawn index.
            requirement_violated[bad_indices] = (
                np.argmax(np.cumsum(violated, axis=1) > pick[:, None], axis=1) + 1
            )
    requirement_violated[model_rejected] = 0
    return ProjectionPairEvaluation(
        samples,
        evaluation,
        labels.score,
        labels.is_good_performance,
        labels.is_physically_feasible,
        requirement_violated,
        model_rejected,
        performance_mask,
    )


def projection_row_indices(
    samples: FloatArray, solution_box: Box, design_space: Box, pair: tuple[int, int]
) -> IntArray:
    """Return the rows inside the sampling box of one projection (see :func:`projection_box`).

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite full-dimensional rows.
    solution_box, design_space : Box
        Bounds of the coordinates outside and inside ``pair``.
    pair : tuple[int, int]
        Two displayed coordinate indices.

    Returns
    -------
    IntArray
        Increasing zero-based row indices, possibly empty.
    """
    lower, upper = solution_box.lower.copy(), solution_box.upper.copy()
    lower[list(pair)], upper[list(pair)] = (
        design_space.lower[list(pair)],
        design_space.upper[list(pair)],
    )
    return np.flatnonzero(np.all((samples >= lower) & (samples <= upper), axis=1))


def projection_row_indices_by_pair(
    samples: FloatArray, solution_box: Box, design_space: Box, pairs: Sequence[tuple[int, int]]
) -> tuple[IntArray, ...]:
    """Return the rows inside the sampling box of each projection, in pair order.

    The rows of each pair equal those of :func:`projection_row_indices`.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite full-dimensional rows.
    solution_box, design_space : Box
        Bounds of the coordinates outside and inside each pair.
    pairs : sequence of tuple[int, int]
        Pairs of two distinct displayed coordinate indices.

    Returns
    -------
    tuple of IntArray
        Increasing zero-based row indices of each pair.

    Notes
    -----
    The function counts, for each row, the coordinates outside the solution box. A row belongs to
    pair ``(i, j)`` when this count, less the outside tests of ``i`` and ``j``, is zero and ``i``
    and ``j`` lie inside the design space. The comparisons are the same and the count is an integer,
    so the rows are identical. The work is one pass over the matrix plus one pass over the rows per
    pair, instead of one pass over the matrix per pair.
    """
    outside_box = ~((samples >= solution_box.lower) & (samples <= solution_box.upper))
    inside_space = (samples >= design_space.lower) & (samples <= design_space.upper)
    outside_count = np.count_nonzero(outside_box, axis=1)
    return tuple(
        np.flatnonzero(
            (outside_count - outside_box[:, first] - outside_box[:, second] == 0)
            & inside_space[:, first]
            & inside_space[:, second]
        )
        for first, second in pairs
    )


def row_aligned_metadata(evaluation: DesignEvaluation) -> dict[str, np.ndarray]:
    """Return the known numeric metadata arrays of an evaluation, one row per evaluated row.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluated rows. Its metadata can be a mapping, an object with attributes, or None.

    Returns
    -------
    dict[str, numpy.ndarray]
        Each present entry of ``KNOWN_NUMERIC_ARRAYS``, in that order; an absent entry is left
        out. A normalization factor is broadcast to ``(n_rows, n_columns)`` as a read-only view; a
        scalar factor takes the column count of its deficit matrix. The other arrays are returned
        as given.
    """
    metadata = evaluation.metadata
    number_rows, performance_columns = evaluation.performance_deficit.shape
    physical_columns = evaluation.physical_feasibility_deficit.shape[1]
    arrays: dict[str, np.ndarray] = {}
    for name in KNOWN_NUMERIC_ARRAYS:
        value = (
            metadata.get(name) if isinstance(metadata, Mapping) else getattr(metadata, name, None)
        )
        if value is None:
            continue
        array = np.asarray(value)
        if "normalization_factor" in name:
            width = (
                array.shape[-1]
                if array.ndim
                else (physical_columns if name.startswith("physical") else performance_columns)
            )
            array = np.broadcast_to(array, (number_rows, width))
        arrays[name] = array
    return arrays


@dataclass(frozen=True, slots=True, eq=False)
class SharedEvaluationMetadata(ImmutableArrayRecord):
    """One read-only snapshot of evaluation metadata that several projection pairs share.

    Cross-pair batching evaluates the rows of all pairs together, so one metadata object describes
    the rows of every pair. A projection record copies its metadata mapping, but it keeps a record
    of this type as the same object. The kept metadata therefore grows with the evaluated rows, not
    with the number of pairs times the rows.

    Attributes
    ----------
    metadata : object
        Read-only snapshot of the combined evaluator metadata. Supported containers and arrays are
        copied once. Other objects keep their identity.
    """

    metadata: object


def select_evaluation_rows(
    evaluation: DesignEvaluation, row_indices: IntArray, *, source_metadata: object
) -> DesignEvaluation:
    """Select evaluation rows with their known numeric metadata arrays.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Complete evaluation of the input rows.
    row_indices : IntArray
        Zero-based input rows to select.
    source_metadata : object
        Stored as ``source_evaluation_metadata``. It keeps the opaque metadata of the input rows,
        whose row selection rule is unknown.

    Returns
    -------
    DesignEvaluation
        Selected deficits. The metadata holds ``source_row_indices``,
        ``source_evaluation_metadata``, and read-only row selections of the known numeric arrays.
    """
    metadata: dict[str, object] = {
        "source_row_indices": read_only_array(row_indices),
        "source_evaluation_metadata": source_metadata,
    }
    for name, array in row_aligned_metadata(evaluation).items():
        metadata[name] = read_only_array(array[row_indices])
    return DesignEvaluation(
        evaluation.performance_deficit[row_indices],
        evaluation.physical_feasibility_deficit[row_indices],
        metadata,
    )


def select_projection_evidence(
    source: ProjectionPairEvaluation, row_indices: IntArray
) -> ProjectionPairEvaluation:
    """Select rows of labeled projection evidence and keep the input row identities.

    The evaluation is selected with :func:`select_evaluation_rows`, which keeps the complete
    metadata of ``source`` as ``source_evaluation_metadata``. ``performance_active`` is kept whole.
    """
    evaluation = select_evaluation_rows(
        source.evaluation, row_indices, source_metadata=source.evaluation.metadata
    )
    return ProjectionPairEvaluation(
        source.samples[row_indices],
        evaluation,
        source.score[row_indices],
        source.is_good[row_indices],
        source.is_feasible[row_indices],
        source.requirement_violated[row_indices],
        source.model_rejected[row_indices],
        source.performance_active,
    )


def _raise_if_cancelled(cancel_requested: Callable[[], bool] | None) -> None:
    """Raise XRayEvaluationCancelledError when ``cancel_requested`` returns True."""
    if cancel_requested is not None and cancel_requested():
        raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")


def _active_requirement_mask(value: ArrayLike | None, size: int, name: str) -> BoolArray:
    """Return a validated active-requirement mask; None activates all ``size`` columns.

    An integer 0/1 vector is rejected, so a mask cannot be confused with indices.

    Raises
    ------
    ValueError
        ``value`` is not a Boolean vector of length ``size``; ``name`` appears in the message.
    """

    if value is None:
        return np.ones(size, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (size,):
        raise ValueError(f"{name} must be a boolean vector matching the deficit columns")
    return np.asarray(mask, dtype=bool)
