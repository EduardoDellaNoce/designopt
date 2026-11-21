# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sample, evaluate, and classify two-variable projections for plots and X-Ray sessions.

The module evaluates projection samples in batches and labels them with a performance active
mask. It preserves sample alignment for normalized deficits and supported numeric metadata.

Notes
-----
The performance active mask disables selected performance columns in the labels, scores, and
violation indices; the retained deficits stay raw. Every physical feasibility column always
takes part in the feasibility label. Bounded batches limit library-owned temporary arrays while
preserving sample order. With several batches, the metadata keeps the complete evaluator
metadata of every batch in batch order, so the batch size never removes evidence.
``evaluate_projection_pair`` holds the one projection contract that
:func:`designoptpy.sso.plotting.evaluate_selective_projection` and the X-Ray session use.
``QoiMaskEvaluator`` applies the mask inside an evaluator, for the X-Ray optimizer.
The random marker criterion draws from a marker stream that :func:`marker_generator` derives
from the run generator. Marker draws therefore never change the samples.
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
    """Disable inactive quantity of interest deficit columns.

    An empty active mask leaves the evaluation unchanged. A declared mask must match the
    performance deficit width.

    This wrapper changes how an existing evaluator supplies performance deficits. A wrapper that
    adapts an existing interface is an adapter.

    Notes
    -----
    Columns correspond to declared quantities by position. Setting inactive deficits to
    negative infinity removes their ordinary requirement violations. Positive infinity stays,
    because it rejects an invalid model row independently of activation.
    The underlying evaluator remains caller owned. This adapter does not infer or change
    measure limits. The X-Ray optimizer uses it through
    :meth:`designoptpy.sso.xray.XRayDomain.effective_evaluator`, because the optimizer sees only
    deficits. Projections do not use it: they keep the raw deficits and apply the activation
    to their labels (:func:`evaluate_projection_pair`).
    """

    evaluator: DesignEvaluator = field(metadata={"immutable": "opaque"})
    active: np.ndarray

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return evaluation data with inactive performance columns disabled.

        The method evaluates the sample rows first. It preserves physical feasibility deficits
        and metadata. It rejects a mask that does not match the declared width.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Finite real designs, one sample per row, passed unchanged to the wrapped evaluator.

        Returns
        -------
        DesignEvaluation
            Deficits with ``n_samples`` rows. Inactive performance columns hold negative
            infinity, except entries that were positive infinity. Physical feasibility deficits
            and metadata are those of the wrapped evaluator.

        Raises
        ------
        ValueError
            If the mask is not empty and its length differs from the number of performance
            deficit columns.

        Notes
        -----
        The method copies performance deficits and sets inactive finite positions to negative
        infinity. Positive-infinity rejection signals stay unchanged.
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
    """Evaluate sample rows in bounded batches and combine aligned results.

    The function requires consistent deficit widths and supported numeric metadata across
    batches. It checks cancellation before each batch. It calls ``admit_arrays`` with each
    validated numeric schema before retaining its arrays. It returns one aligned
    ``DesignEvaluation``.

    Performance measures, physical feasibility measures, prediction-range masks, and
    normalization factors have named arrays. Their schema specifies column count and
    element data type. Every array must align with sample rows.

    A normalization row can apply to every sample row. Repeating compatible length-one axes during
    array operations is broadcasting.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)``, or a function that accepts the same matrix with one
        sample per row.
    samples : numpy.ndarray, shape (n_samples, n_variables)
        Finite real designs to evaluate, one sample per row, with ``n_samples >= 1``.
    batch_size : int
        Positive maximum number of rows passed to one evaluator call.
    admit_arrays : callable, optional
        Function called with ``{array name: (column count, data type)}`` for each batch
        before its arrays are retained. The X-Ray session uses it to record the array
        layout in its diagnostic memory estimate and to reject a layout change. It can raise
        to reject the batch. ``None`` admits every schema.
    cancel_requested : callable, optional
        Function without arguments that returns True to stop before the next batch. ``None``
        never cancels.

    Returns
    -------
    DesignEvaluation
        Deficits with ``n_samples`` rows in sample order. With one batch, the metadata keeps
        the evaluator representation. Mapping metadata and data-class fields get read-only
        copies of the known numeric arrays. Other metadata objects are returned unchanged,
        so their arrays stay owned by the caller and can stay writable. With more than one
        batch, the metadata is a dictionary. It holds the concatenated known numeric arrays
        (new arrays), ``chunk_lengths``, and ``batch_metadata``. ``batch_metadata`` is a tuple
        with the normalized metadata of each batch, in batch order. Each entry holds every
        evaluator field of its batch, for example ``response_metadata`` or an uncertainty
        array. Every batch before the last one is a read-only snapshot (see
        :func:`designoptpy.core.arrays.snapshot_value`), taken before the next evaluator call, so
        an evaluator that reuses one output buffer cannot change the metadata of an earlier batch.

    Raises
    ------
    ValueError
        If deficit widths, numeric array schemas, or array availability change between
        batches. Also if a numeric array is not real or does not align with the sample rows.
    XRayEvaluationCancelledError
        If ``cancel_requested`` returns True before a batch.

    Notes
    -----
    The function copies supported numeric arrays into read-only arrays. It broadcasts
    normalization factors to sample rows and stores each prediction-range mask as one column.
    It concatenates the known numeric arrays in sample order. It keeps the complete metadata
    of each batch in ``batch_metadata``, aligned with ``chunk_lengths``, because only the
    known arrays have a defined concatenation rule. The retained evidence therefore does not
    depend on the batch size. If only one batch is evaluated, it retains the metadata
    representation of that batch.

    Every row must be evaluated independently. An evaluator whose result for one row depends
    on the other rows of its batch can give results that depend on ``batch_size``.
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

    Parameters
    ----------
    metadata : object
        Evaluator metadata of one batch: a mapping, a data class, another object, or None.

    Returns
    -------
    object
        A data class gets a copy whose initialized fields are snapshots. Other metadata is
        passed to :func:`designoptpy.core.arrays.snapshot_value`: mappings become read-only
        mappings, arrays become read-only copies, and unsupported objects keep their identity.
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
    """Hold the samples, evaluation, and row diagnostics of one projection pair.

    Every array has one entry or one row per sample. ``requirement_violated`` is a one-based
    performance column index; zero means no ordinary violation. ``performance_active`` has
    one entry per performance-deficit column. ``evaluation`` holds the raw deficits.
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

    The rows span the design space in the two ``pair`` coordinates and the solution box in
    every other coordinate. This is the sampling step of :func:`evaluate_projection_pair`.

    Parameters
    ----------
    solution_box : Box
        Finite box that bounds every coordinate outside ``pair``.
    design_space : Box
        Finite box that bounds the two ``pair`` coordinates.
    pair : tuple[int, int]
        Two distinct zero-based coordinate indices.
    number_samples : int
        Positive number of rows.
    rng : numpy.random.Generator
        Random generator of the default or custom sampler. Sampling advances it.
    sampling_method : callable, optional
        Custom sampler ``sampling_method(projection_box, number_samples, rng, **options)``.
        ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object], optional
        Keywords passed unchanged to ``sampling_method``. The uniform default sampler takes
        no keywords, so nonempty options without ``sampling_method`` raise ``ValueError``.

    Returns
    -------
    FloatArray, shape (number_samples, n_variables)
        New finite rows inside the projection box, owned by the caller.

    Raises
    ------
    ValueError
        If ``sampling_options`` holds an entry and ``sampling_method`` is ``None``
        (``"sampling_options requires sampling_method"``), before any draw, so ``rng`` does not
        advance. Also if a custom sampler returns a wrong shape, non-finite values, or rows
        outside the projection box.

    Notes
    -----
    A custom sampler can return its own output buffer and fill it again at its next call.
    The function therefore copies the rows of a custom sampler. A caller that keeps the rows
    of several pairs before it evaluates them, as cross-pair batching does, then keeps the
    rows of each pair and not the last rows of the buffer.

    The uniform default draw has no keywords. An option without a sampler would change
    nothing and report nothing, so the function rejects it instead of ignoring it.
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

    The function draws one seed from a copy of ``generator`` and starts a new generator from
    that seed. ``generator`` keeps its state. Two generators with equal bit states give equal
    marker streams. Callers derive the stream before the first sample draw, so the stream
    follows from the initial state of the run.

    Parameters
    ----------
    generator : numpy.random.Generator
        Run generator, usually the sampling generator before its first draw. Its state is
        copied, not changed.

    Returns
    -------
    numpy.random.Generator
        New generator for the random marker criterion. Its seed is an integer in
        ``[0, 2**63 - 1]``.

    Notes
    -----
    The random marker criterion selects one violated requirement for each bad row. When it
    drew from the sampling generator, every marker draw moved the sampling stream, so the
    samples of later pairs depended on the criterion and on the evaluation order. A separate
    stream for the markers keeps the samples equal for both criteria. The marker draws visit
    the rows of the pairs in pair order in every evaluation mode, so ``batch_across_pairs``
    does not change them.

    The seed is a draw from a copy of the state, so the marker stream is reproducible from a
    recorded ``initial_rng_state``. ``copy.deepcopy`` copies the bit state of every
    generator, also of a generator with a user-defined seed sequence. Limit: a seed derived
    from the sampling stream does not prove statistical independence from the samples.
    """
    seed = int(copy.deepcopy(generator).integers(0, np.iinfo(np.int64).max, endpoint=True))
    return np.random.default_rng(seed)


def projection_box(solution_box: Box, design_space: Box, pair: tuple[int, int]) -> Box:
    """Return the sampling box of one two-variable projection.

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
        The design-space bounds in the two ``pair`` coordinates and the solution-box bounds
        in every other coordinate.

    Notes
    -----
    A projection shows how the classes change across the whole design space in its two
    coordinates, while every other coordinate stays inside the solution box. An edit of the
    solution-box bounds of a coordinate in ``pair`` therefore leaves this box unchanged.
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

    The function samples the two ``pair`` coordinates over the design space and every other
    coordinate inside the solution box. It evaluates the rows in batches of at most
    ``batch_size``. Then it labels performance, physical feasibility, model rejection, and
    the performance requirement that colors each bad row.

    The default sampler draws uniform rows from ``rng``. A custom sampler is called as
    ``sampling_method(projection_box, number_samples, rng, **sampling_options)``. It must
    return a finite real ``(number_samples, n_variables)`` array inside the projection box.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Object with ``evaluate(samples)``, or a function that accepts one sample per row.
    solution_box : Box
        Finite box that bounds every coordinate outside ``pair``.
    design_space : Box
        Finite design-space box that bounds the two ``pair`` coordinates. It has the same
        dimension as ``solution_box``.
    pair : tuple[int, int]
        Two distinct zero-based coordinate indices for the projection axes.
    number_samples : int
        Positive number of full-dimensional rows to generate.
    rng : numpy.random.Generator
        Random generator of the default or custom sampler. Sampling advances it.
    marker_rng : numpy.random.Generator
        Marker stream of the run (see :func:`marker_generator`). Only the random marker
        criterion draws from it.
    batch_size : int
        Positive maximum number of rows passed to one evaluator call.
    sampling_method : callable, optional
        Custom sampler with the call form above. ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object], optional
        Keywords passed unchanged to ``sampling_method``.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule that combines good performance and physical feasibility into acceptable and
        useful labels.
    performance_active : array_like of bool, optional
        Boolean vector with one entry per performance-deficit column. ``None`` activates
        every column. Every physical feasibility column always takes part in the
        feasibility label.
    performance_scoring : DeficitScoringPolicy, optional
        Performance-deficit weights and scoring functions. ``None`` selects the default
        policy. The physical feasibility label needs no score, so it takes no policy.
    marker_colors_criterion : {"worst", "random"}, default="worst"
        Rule that selects the violated performance column reported for each bad row.
    admit_arrays : callable, optional
        Schema admission function passed to :func:`evaluate_projection_batches`.
    cancel_requested : callable, optional
        Cancellation function passed to :func:`evaluate_projection_batches`.

    Returns
    -------
    ProjectionPairEvaluation
        Samples and the combined evaluation with the raw deficits. Then scores, and the
        good-performance and physical feasibility labels. Then the one-based violated
        performance column (zero for none or for a model-rejected row), the model-rejection
        mask, and the validated performance active mask.

    Raises
    ------
    ValueError
        If ``sampling_options`` holds an entry without ``sampling_method``, before any draw
        or evaluator call. If a custom sampler returns a wrong shape, non-finite values, or
        rows outside the projection box. Also if the active mask is not a Boolean vector of
        the deficit width.
    XRayEvaluationCancelledError
        If cancellation is requested before an evaluation batch.

    Notes
    -----
    A row is model rejected when any of its deficits is positive infinity, the evaluator
    rejection signal. ``FastForwardEvaluator`` rejects a surrogate prediction outside its
    trusted range this way. A rejected row has no ordinary violation index, because its model
    result is unavailable rather than a finite requirement violation.

    The active mask replaces inactive finite performance deficits with negative infinity,
    the neutral value, in a copy that feeds the labels, scores, and violation indices. The
    returned evaluation keeps the raw deficits, so the numerical margin of a disabled
    requirement stays available for inspection. Positive infinity stays in the copy, so a
    mask cannot hide a rejection. Physical feasibility is mandatory: the feasibility label
    uses every raw physical deficit, so a positive physical deficit always gives an
    infeasible row.
    The worst criterion selects the largest active performance deficit. The random criterion
    draws one violated active column from ``marker_rng`` for each bad row; ``rng`` serves only
    the sampler. The samples therefore do not depend on the criterion.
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
    """Label evaluated design rows without sampling or evaluating a model.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite designs aligned with ``evaluation``. Empty rows are supported.
    evaluation : DesignEvaluation
        Raw performance and physical feasibility deficits and optional metadata.
    marker_rng : numpy.random.Generator
        Marker stream of the run (see :func:`marker_generator`). Only the random criterion
        draws from it: one value for each bad row, in row order.
    requirement_space : RequirementSpace
        Rule combining performance and physical feasibility labels.
    performance_active : array-like of bool or None
        Enabled performance requirements. None enables every column.
    performance_scoring : DeficitScoringPolicy or None
        Performance ranking policy. None uses the default policy. The physical feasibility
        label needs no score, so it takes no policy.
    marker_colors_criterion : {"worst", "random"}
        Rule selecting a violated performance requirement for each ordinary bad row.

    Returns
    -------
    ProjectionPairEvaluation
        Original designs and deficits with aligned labels, scores, and marker indices.

    Notes
    -----
    Inactive finite deficits become negative infinity only for labeling. Positive infinity
    still rejects the row. Physical feasibility always uses every physical requirement.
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
    """Return input row indices inside one selective projection's bounds.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite full-dimensional input rows.
    solution_box, design_space : Box
        Bounds for coordinates outside and inside ``pair``, respectively.
    pair : tuple[int, int]
        Two displayed coordinate indices.

    Returns
    -------
    IntArray
        Increasing zero-based input row indices. An empty panel returns an empty vector.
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
    """Return the input row indices inside the bounds of each selective projection.

    The rows of each pair equal :func:`projection_row_indices`, but the coordinate tests run
    once for all pairs. A row lies inside the bounds of pair ``(i, j)`` when coordinates
    ``i`` and ``j`` lie inside the design space and every other coordinate lies inside the
    solution box.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Finite full-dimensional input rows.
    solution_box, design_space : Box
        Bounds for coordinates outside and inside each pair, respectively.
    pairs : sequence of tuple[int, int]
        Pairs of two distinct displayed coordinate indices.

    Returns
    -------
    tuple of IntArray
        Increasing zero-based input row indices of each pair, in pair order.

    Notes
    -----
    The function counts, for each row, the coordinates outside the solution box. A row
    belongs to pair ``(i, j)`` when this count, less the outside tests of ``i`` and ``j``, is
    zero, so no other coordinate is outside, and ``i`` and ``j`` lie inside the design space.
    The comparisons are the same as in :func:`projection_row_indices` and the count is an
    integer, so the selected rows are identical. The work is one pass over the matrix plus one
    pass over the rows per pair, instead of one pass over the matrix per pair.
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
    """Return the known numeric metadata arrays of an evaluation with one row per evaluated row.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluated rows. Its metadata can be a mapping, an object with attributes, or None.

    Returns
    -------
    dict[str, numpy.ndarray]
        Each present entry of ``KNOWN_NUMERIC_ARRAYS``, in that order. A normalization
        factor is broadcast to ``(n_rows, n_columns)``, a read-only view; the other arrays
        are returned as given. An absent entry is left out.

    Notes
    -----
    A normalization factor can be one scalar for every column and row. A scalar has no column
    axis, so it takes the column count of its deficit matrix, as in
    :func:`evaluate_projection_batches`.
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
    """Hold one read-only snapshot of evaluation metadata that several projection pairs share.

    Cross-pair batching evaluates the rows of all pairs together, so one evaluator metadata
    object describes the rows of every pair. Each pair keeps a reference to this one record.
    A projection record copies its metadata mapping, but it keeps a record of this type as the
    same object. The retained metadata therefore grows with the evaluated rows, not with the
    number of pairs times the rows.

    Attributes
    ----------
    metadata : object
        Read-only snapshot of the combined evaluator metadata. Supported containers and
        arrays are copied once. Other objects keep their identity.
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
        Zero-based input row indices to select.
    source_metadata : object
        Value stored as ``source_evaluation_metadata``. It keeps the opaque metadata of the
        input rows, whose per-row selection rule is unknown.

    Returns
    -------
    DesignEvaluation
        Selected deficits. The metadata holds ``source_row_indices``, which identifies the
        input rows, ``source_evaluation_metadata``, and read-only row selections of the known
        numeric arrays.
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
    """Select aligned projection evidence and retain the input row identities.

    Parameters
    ----------
    source : ProjectionPairEvaluation
        Complete labeled input rows, before selecting a projection panel.
    row_indices : IntArray
        Zero-based input row indices selected for the panel.

    Returns
    -------
    ProjectionPairEvaluation
        Selected designs, labels, deficits, and known numeric metadata arrays. Metadata
        ``source_row_indices`` identifies the original rows. ``source_evaluation_metadata``
        retains opaque metadata whose per-row selection rule is unknown.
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
    """Raise XRayEvaluationCancelledError when the cancellation function returns True.

    Parameters
    ----------
    cancel_requested : Callable[[], bool] | None
        Function without arguments, or ``None`` for no cancellation.

    Raises
    ------
    XRayEvaluationCancelledError
        If ``cancel_requested`` returns True.
    """
    if cancel_requested is not None and cancel_requested():
        raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")


def _active_requirement_mask(value: ArrayLike | None, size: int, name: str) -> BoolArray:
    """Validate one optional active-requirement mask.

    ``None`` activates all ``size`` columns. Otherwise the function requires a Boolean vector
    of length ``size``. An integer 0/1 vector is rejected, so a mask cannot be confused with
    indices.

    Parameters
    ----------
    value : array_like of bool or None
        Caller mask with one entry per deficit column, or ``None``.
    size : int
        Nonnegative number of deficit columns.
    name : str
        Argument name used in the error message.

    Returns
    -------
    BoolArray, shape (size,)
        Active-column mask. True marks a column whose deficit takes part in labeling.

    Raises
    ------
    ValueError
        If ``value`` is not a Boolean vector of length ``size``.
    """

    if value is None:
        return np.ones(size, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (size,):
        raise ValueError(f"{name} must be a boolean vector matching the deficit columns")
    return np.asarray(mask, dtype=bool)
