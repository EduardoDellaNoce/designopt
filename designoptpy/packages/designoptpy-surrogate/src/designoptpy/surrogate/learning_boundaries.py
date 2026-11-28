# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate learning inputs, normalize mapping outputs, and apply the shared round rules.

The module preserves absent measures as None and pairs available measures with design rows.
Shared checks apply the same dimensions and box-membership rules across learning workflows.
The selected regression response must be finite; the unselected measures can hold signed
infinite requirement signals. Classification and calibration truth can retain signed
infinite signals through an explicit scope option. NaN always raises an error.
Every learning trainer uses the same evaluation-budget stop rule.
The same rule decides which completed round is the final round.
``LearningStopReason`` names the rule that stopped a run.

Finiteness means values contain neither NaN (not a number) nor infinity.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import BottomUpMapping, coerce_mapping_result
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate.model_protocols import RetainedPredictionModel, _real_numeric_array


class LearningStopReason(StrEnum):
    """Name the rule that stopped an active-learning run.

    Every learning result reports one of these values in ``stop_reason``. The first rule
    that applies stops the run. A string enumeration (``StrEnum``) is a fixed set of named
    values that are also strings, so ``result.stop_reason == "evaluation-budget"`` holds
    and logs show the plain value.

    Attributes
    ----------
    ITERATIONS_COMPLETED
        Every requested round ran.
    EVALUATION_BUDGET
        ``max_evaluations`` left no new expensive evaluation for another round.
    NO_NOVEL_DESIGNS
        :func:`~designoptpy.surrogate.top_down.train_top_down` received an empty initial
        design matrix. In the Bayesian, support-vector machine (SVM), and basic
        ``train_active`` trainers, also a round that found no novel design to evaluate.
        In the top-down trainers, also such a round when ``stop_without_progress`` is
        true.

    Notes
    -----
    The Bayesian, SVM, and basic trainers stop at their first round without a novel
    design, also when it is the last round. Their next round would draw the same kind of
    proposal from the same model, so it is unlikely to find a novel design. By default
    the top-down trainers do not stop there. Their cadences alternate the samplers, and
    each round draws new starts or pools, so a later round can still find a novel design.
    A default top-down run therefore ends by the iteration count or the evaluation budget.
    With ``stop_without_progress=True`` it also stops after a round that requested
    proposals but found no novel design. That saves the later acquisition work at the
    risk of missing designs that a later round would find.
    """

    ITERATIONS_COMPLETED = "iterations-completed"
    EVALUATION_BUDGET = "evaluation-budget"
    NO_NOVEL_DESIGNS = "no-novel-designs"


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
        None marks absent measures. It does not mean a zero response.
    metadata : object, optional
        Collaborator evidence. Ordinary array/container evidence is snapshotted;
        opaque collaborator objects retain identity under value equality.

    Notes
    -----
    Response metadata is additional data returned by the mapping.
    Ordinary containers include arrays, dictionaries, lists, and tuples. Custom objects
    retain their original identity when equality is checked.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LearningRunOptions(ImmutableArrayRecord):
    """Effective controls retained independently of history mode.

    Parameters
    ----------
    iterations, candidate_count : int
        Requested rounds and pool size (zero when route-specific).
    maximum_evaluations : int or None
        Effective budget for new expensive rows. None means no budget.
    allow_repeated_evaluations : bool
        Whether deliberate repeats are permitted.
    retain_trace : bool
        Whether the result stores the completed-round records.
    initial_rng_state : mapping
        Immutable (cannot be changed) initial random-generator state.
    route_options : mapping, optional
        Effective route-specific configuration and callback option mappings.

    Notes
    -----
    The trainers read their budget from this record and apply one shared stop rule:
    a round starts only while one evaluation remains.
    """

    iterations: int
    candidate_count: int
    maximum_evaluations: int | None
    allow_repeated_evaluations: bool
    retain_trace: bool
    initial_rng_state: Mapping[str, Any]
    route_options: Mapping[str, object] | None = None


# Canonical text values of measure_choice. "solution" is a second name for performance.
_MEASURE_CHOICE_NAMES: Final[tuple[str, ...]] = ("performance", "solution", "physical-feasibility")


def _measure_choice_key(name: str) -> str:
    """Return the comparison key of a measure selector name.

    Parameters
    ----------
    name : str
        Any text.

    Returns
    -------
    str
        ``name`` case folded, with every ``-`` and ``_`` removed.
    """
    return name.casefold().replace("-", "").replace("_", "")


def _canonical_measure_choice(measure_choice: str | int) -> str | int:
    """Return the performance or physical feasibility selector in its canonical form.

    Parameters
    ----------
    measure_choice : str or int
        ``1``, ``"performance"``, or ``"solution"`` selects performance measures.
        ``2`` or ``"physical-feasibility"`` selects physical feasibility measures.
        Names ignore case, hyphens, and underscores, a wider rule than the choice-name rule
        of :mod:`designoptpy.core.choices`. Booleans are rejected.

    Returns
    -------
    str or int
        The canonical name that a text selects, for example ``"physical-feasibility"`` for
        ``"PHYSICAL_FEASIBILITY"``, or the integer selector unchanged. Option and result
        records store this value, so they never hold the spelling of the caller.

    Raises
    ------
    ValueError
        If ``measure_choice`` is a Boolean, another integer, or another name. The message
        lists the canonical names.

    Notes
    -----
    The wider rule keeps the spellings that this selector accepted before the choice-name
    rule, such as ``"physicalfeasibility"``. No two canonical names have the same key.
    """

    if isinstance(measure_choice, bool):
        raise ValueError("measure_choice must select performance or physical feasibility")
    if isinstance(measure_choice, (int, np.integer)):
        if int(measure_choice) not in (1, 2):
            raise ValueError("numeric measure_choice must be one or two")
        return measure_choice
    key = _measure_choice_key(str(measure_choice))
    for name in _MEASURE_CHOICE_NAMES:
        if _measure_choice_key(name) == key:
            return name
    listed = ", ".join(repr(name) for name in _MEASURE_CHOICE_NAMES)
    raise ValueError(f"measure_choice must be one of {listed}, 1, or 2; got {measure_choice!r}")


def _use_performance(measure_choice: str | int) -> bool:
    """Resolve the performance or physical feasibility measure selector.

    Parameters
    ----------
    measure_choice : str or int
        A selector that :func:`_canonical_measure_choice` accepts.

    Returns
    -------
    bool
        True selects performance measures. False selects physical feasibility measures.

    Raises
    ------
    ValueError
        If ``measure_choice`` is a Boolean, another integer, or another name.
    """

    canonical = _canonical_measure_choice(measure_choice)
    if isinstance(canonical, str):
        return canonical != "physical-feasibility"
    return int(canonical) == 1


def _evaluate_bottom_up(
    mapping: BottomUpMapping | Callable[[FloatArray], object],
    designs: FloatArray,
    *,
    allow_infinite: bool = False,
) -> BottomUpEvaluation:
    """Evaluate a bottom-up mapping and convert its result with the core mapping contract.

    Parameters
    ----------
    mapping : BottomUpMapping or callable
        A response-capable mapping, or a callable. Either returns a result that
        :func:`designoptpy.core.coerce_mapping_result` accepts.
    designs : ndarray of shape (n_samples, n_dimensions)
        Finite designs already validated by the workflow.
    allow_infinite : bool, default=False
        True retains signed infinite responses in both performance and physical
        feasibility measures. Classification, calibration, and regression workflows use
        this option.

    Returns
    -------
    BottomUpEvaluation
        Performance and physical feasibility measures with one row per design.
        Values are finite unless allow_infinite is true. NaN always raises an error.
        None marks absent performance or physical feasibility measures.

    Raises
    ------
    TypeError
        If the result has none of the forms that ``coerce_mapping_result`` accepts.
    ValueError
        If tuple structure, numeric type, row alignment, NaN, or the scoped
        finiteness requirement is invalid.

    Notes
    -----
    A callable is a function or object that supports a function call.
    Signed infinity is an explicit requirement signal, so measures can keep
    it. A mapping returns it, for example, for a design that a failed analysis rejects.
    A fitted regression model uses only the selected measures. The trainers pass a
    selected row with an infinite response to the model fit or update. The complete-row
    filter of the model leaves that row out, and the records keep the raw value. A fit
    or a batch without any finite selected row still raises. The function never inspects
    the unselected measures, which stay unchanged in the records.
    """

    raw = mapping.response(designs) if hasattr(mapping, "response") else mapping(designs)
    result = coerce_mapping_result(raw, designs.shape[0], finite=not allow_infinite)
    return BottomUpEvaluation(result.performance, result.physical_feasibility, result.metadata)


def _chosen_measure(evaluation: BottomUpEvaluation, use_performance: bool) -> FloatArray:
    """Select the requested measures from a bottom-up evaluation.

    Parameters
    ----------
    evaluation : BottomUpEvaluation
        Validated mapping outputs.
    use_performance : bool
        True selects ``performance``; False selects ``physical_feasibility``.

    Returns
    -------
    ndarray of shape (n_samples, n_outputs)
        The selected response matrix. It can hold signed infinity, which marks a
        rejected design; it holds no NaN.

    Raises
    ------
    ValueError
        If the mapping did not return the selected measures. The error names the missing
        performance or physical feasibility measures. Absence does not mean a zero response.

    Notes
    -----
    Regression learning passes the selected rows unchanged to the model. A row with an
    infinite response gives no regression information, so the complete-row filter of
    the model fit or update leaves it out.
    """
    chosen = evaluation.performance if use_performance else evaluation.physical_feasibility
    name = "performance" if use_performance else "physical-feasibility"
    if chosen is None:
        raise ValueError(f"bottom-up mapping did not return the selected {name} measures")
    return chosen


def _evaluate_measure(
    function: Callable[[FloatArray], FloatArray],
    designs: FloatArray,
    columns: int | None = None,
) -> FloatArray:
    """Evaluate a regression measure callback and validate its sample-major result.

    Parameters
    ----------
    function : callable
        Measure callback of ``train_active`` or ``train_top_down``.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated designs to evaluate.
    columns : int, optional
        Required output count. Omission accepts the first batch's output count.

    Returns
    -------
    ndarray of shape (n_samples, n_outputs)
        Responses without NaN. Signed infinity marks a rejected design. A response
        vector becomes one output column.

    Raises
    ------
    ValueError
        If the result is not real, has the wrong shape, or holds NaN.

    Notes
    -----
    NaN is an unknown response, so it is an error. Signed infinity is a rejection
    signal. The model fit or update leaves such a row out of the regression and raises
    only when no finite row remains, so one rejected design does not end the run.
    """
    measures = _real_numeric_array(function(designs), name="measure_function response")
    if measures.ndim == 1:
        measures = measures[:, None]
    if (
        measures.ndim != 2
        or measures.shape[0] != designs.shape[0]
        or (columns is not None and measures.shape[1] != columns)
        or np.any(np.isnan(measures))
    ):
        raise ValueError("measure_function returned an invalid sample-major measure matrix")
    return measures


def _validate_box_sample(
    sample: ArrayLike,
    design_space: Box,
    *,
    expected_rows: int | None = None,
    source: str = "sampling function",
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
    source : str, default="sampling function"
        Name of the designs' origin, used in the error message.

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
    designs = _real_numeric_array(sample, name=f"designs from {source}")
    if (
        designs.ndim != 2
        or designs.shape[1] != design_space.dimension
        or designs.shape[0] == 0
        or (expected_rows is not None and designs.shape[0] != expected_rows)
        or np.any(~np.isfinite(designs))
        or np.any(designs < design_space.lower)
        or np.any(designs > design_space.upper)
    ):
        raise ValueError(f"invalid or out-of-bounds designs from {source}")
    return designs


def _draw_box_sample(
    sampler: BoxSamplingFunction,
    box: Box,
    count: int,
    rng: np.random.Generator,
    options: Mapping[str, object] | None = None,
) -> FloatArray:
    """Draw ``count`` designs from a box sampler and validate them before any evaluation.

    Parameters
    ----------
    sampler : BoxSamplingFunction
        Called as ``sampler(box, count, rng, **options)``.
    box : Box
        Inclusive sampling domain.
    count : int
        Positive number of required rows.
    rng : numpy.random.Generator
        Random source passed to the sampler.
    options : mapping, optional
        Keyword arguments for the sampler.

    Returns
    -------
    ndarray of shape (count, box.dimension)
        Finite float64 designs inside the box.

    Raises
    ------
    ValueError
        If the sampler result is not real, has another shape or row count, is not
        finite, or leaves the box.
    """
    return _validate_box_sample(
        sampler(box, count, rng, **dict(options or {})),
        box,
        expected_rows=count,
    )


def _existing_rows(proposed: FloatArray, existing: FloatArray) -> BoolArray:
    """Mark exact repeated designs without allocating an all-pairs comparison.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Finite proposed designs.
    existing : ndarray of shape (n_existing, n_dimensions)
        Finite known designs.

    Returns
    -------
    ndarray of bool, shape (n_proposed,)
        True where a proposed row equals a known row in every coordinate.

    Notes
    -----
    The test has two steps.

    1. A coordinate prefilter keeps only the proposed rows whose value in each column
       occurs in the same column of ``existing``. Equal rows have equal values in every
       column, so the prefilter cannot drop a match. ``numpy.isin`` compares by value,
       so ``0.0`` and ``-0.0`` match, as they do in the exact test. The loop stops when
       no row remains; for a continuous random pool this usually happens after the
       first column.
    2. The exact test represents each remaining row as a tuple key and tests membership
       in the set of known rows. Set membership identifies exact duplicates without a
       candidate-by-training-by-coordinate comparison array.

    The prefilter replaces one Python tuple per proposed row by a few vectorized
    column tests, so the cost no longer grows with Python work per pool row.
    """
    possible = np.arange(proposed.shape[0])
    for column in range(proposed.shape[1]):
        if possible.size == 0:
            break
        possible = possible[np.isin(proposed[possible, column], existing[:, column])]
    found = np.zeros(proposed.shape[0], dtype=np.bool_)
    if possible.size:
        known = {tuple(row) for row in existing}
        found[possible] = [tuple(row) in known for row in proposed[possible]]
    return found


def _first_occurrence_mask(values: FloatArray) -> BoolArray:
    """Mark the first copy of each exactly distinct row.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_dimensions)
        Finite sample rows.

    Returns
    -------
    ndarray of bool, shape (n_rows,)
        True for the first occurrence of each distinct row in row order. Later exact
        copies are False.

    Notes
    -----
    The test has two steps.

    1. A coordinate prefilter keeps only the rows whose value in each column occurs
       at least twice among the rows that are still kept. Two equal rows share every
       coordinate value, so both pass every column and the prefilter cannot drop a
       repeat. The one-dimensional ``numpy.unique`` compares by value, so ``0.0`` and
       ``-0.0`` count as one value. The loop stops when fewer than two rows remain;
       for a continuous random pool this usually happens after the first column.
    2. A row-wise ``numpy.unique`` with ``return_index=True`` finds the first copy of
       each distinct row among the remaining rows. All copies of a row remain, so the
       first copy in this subset is also the first copy in ``values``.

    The prefilter replaces the row-wise sort of all rows by a one-column sort in the
    common case. Rows that the prefilter drops have no copy and stay True.
    """
    candidates = np.arange(values.shape[0])
    for column in range(values.shape[1]):
        if candidates.size < 2:
            break
        _, inverse, counts = np.unique(
            values[candidates, column], return_inverse=True, return_counts=True
        )
        candidates = candidates[counts[inverse] > 1]
    first = np.ones(values.shape[0], dtype=np.bool_)
    if candidates.size >= 2:
        _, index = np.unique(values[candidates], axis=0, return_index=True)
        first[candidates] = False
        first[candidates[index]] = True
    return first


def _stable_unique_rows(values: FloatArray) -> FloatArray:
    """Keep first occurrences of exactly duplicated sample rows in their original order.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_dimensions)
        Finite sample rows.

    Returns
    -------
    ndarray of shape (n_unique, n_dimensions)
        A new array with the first copy of each distinct row, in the original order.

    Notes
    -----
    ``_first_occurrence_mask`` states the exact equality rule and its prefilter.
    """
    return values[_first_occurrence_mask(values)]


def _validated_evaluation_ledger(value: ArrayLike | None, design_space: Box) -> FloatArray:
    """Read the evaluation coordinates of a sampling request without inventing responses.

    Parameters
    ----------
    value : array_like of shape (n_known, design_space.dimension) or None
        Finite coordinates of earlier evaluations, as a trainer passes them to a
        candidate strategy or a sampler. None gives an empty ledger.
    design_space : Box
        Current proposal box. Only its dimension is used.

    Returns
    -------
    ndarray of shape (n_unique, design_space.dimension)
        Distinct ledger rows in first-occurrence order.

    Raises
    ------
    ValueError
        If ``value`` is not a finite real matrix with ``design_space.dimension`` columns.

    Notes
    -----
    Exact finite coordinate rows identify known designs; nearby coordinates remain
    distinct. The ledger can retain rows removed by fitting. Historical coordinates can
    lie outside the current proposal box. The box supplies only the required coordinate
    width, so narrowed proposal bounds retain prior evidence.
    """
    if value is None:
        return np.empty((0, design_space.dimension), dtype=np.float64)
    rows = _real_numeric_array(value, "evaluation_ledger")
    if rows.ndim != 2 or rows.shape[1] != design_space.dimension or np.any(~np.isfinite(rows)):
        raise ValueError("evaluation_ledger must contain finite design rows of matching width")
    return _stable_unique_rows(rows)


def _eligible_evaluation_rows(
    proposed: FloatArray,
    known: FloatArray,
    allow_repeats: bool,
) -> FloatArray:
    """Keep eligible observations before expensive evaluation.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Proposed designs in selection order.
    known : ndarray of shape (n_known, n_dimensions)
        Evaluation ledger.
    allow_repeats : bool
        Keep known and repeated proposals when true.

    Returns
    -------
    ndarray of shape (n_eligible, n_dimensions)
        A new array. With repeats, every proposed row in its order. Without repeats,
        the first copy of each distinct row that the ledger does not contain, in
        proposal order.

    Notes
    -----
    A coordinate ledger has no measurements and cannot supply a surrogate fit.
    """
    if allow_repeats:
        return proposed.copy()
    unique = _stable_unique_rows(proposed)
    return np.asarray(unique[~_existing_rows(unique, known)], dtype=np.float64)


def _rows_to_evaluate(
    proposed: FloatArray,
    known: FloatArray,
    allow_repeats: bool,
    remaining_evaluations: int | None,
) -> tuple[IntArray, int]:
    """Choose the proposed rows that a learning round evaluates.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Proposals of one round, in selection order.
    known : ndarray of shape (n_known, n_dimensions)
        Evaluation ledger before this round.
    allow_repeats : bool
        Keep repeated and known proposals when true.
    remaining_evaluations : int or None
        Remaining evaluation budget. None means no budget.

    Returns
    -------
    rows : ndarray of int
        Indices of the proposals to evaluate, in proposal order.
    known_count : int
        Without repeats, the number of distinct proposals that the ledger already
        contains; the round skips them. With repeats, the number of evaluated rows that
        the ledger already contains; the round evaluates them again.

    Notes
    -----
    Without repeats, the function keeps the first copy of each distinct row and removes
    known rows. It then truncates the batch to the remaining evaluation budget.
    Returning indices lets a caller keep other per-proposal arrays aligned.
    With repeats, count known rows after the budget truncation. A known proposal that
    the budget drops is not evaluated, so counting it would report a repeated
    evaluation that never happened.
    """
    rows = np.arange(proposed.shape[0])
    if not allow_repeats:
        rows = np.flatnonzero(_first_occurrence_mask(proposed))
    existing = _existing_rows(proposed[rows], known)
    if not allow_repeats:
        return rows[~existing][:remaining_evaluations], int(np.count_nonzero(existing))
    return rows[:remaining_evaluations], int(np.count_nonzero(existing[:remaining_evaluations]))


def _initial_sample(
    sampler: BoxSamplingFunction,
    region: Box,
    count: int,
    generator: np.random.Generator,
    options: Mapping[str, object] | None,
    allow_repeats: bool,
) -> FloatArray:
    """Draw the initial batch and keep its distinct rows unless repeats are allowed.

    Parameters
    ----------
    sampler : BoxSamplingFunction
        Initial-design sampler.
    region : Box
        Inclusive initial sampling region.
    count : int
        Positive number of rows to draw.
    generator : numpy.random.Generator
        Random source passed to the sampler.
    options : mapping or None
        Keyword arguments for the sampler.
    allow_repeats : bool
        Keep repeated rows when true.

    Returns
    -------
    ndarray of shape (n_selected, region.dimension)
        The validated rows, with ``1 <= n_selected <= count``. Without repeats, the
        first copy of each distinct row in draw order.

    Notes
    -----
    The function validates sampler rows before filtering. A new run starts without known
    designs, so at least one row remains. Dropped duplicate rows consume no
    expensive-evaluation budget.
    """
    proposals = _draw_box_sample(sampler, region, count, generator, options)
    return _eligible_evaluation_rows(
        proposals, np.empty((0, region.dimension), dtype=np.float64), allow_repeats
    )


def _optional_budget(value: int | None, name: str) -> int | None:
    """Validate a nonnegative integer budget of the current run.

    Parameters
    ----------
    value : int or None
        Budget. None means no budget.
    name : str
        Argument name used in the error message.

    Returns
    -------
    int or None
        ``value``, unchanged.

    Raises
    ------
    ValueError
        If ``value`` is a Boolean, not an integer, or negative.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return value


def _learning_run_options(
    iterations: int,
    candidate_count: int,
    *,
    max_evaluations: int | None,
    allow_repeated_evaluations: bool,
    retain_trace: bool,
    initial_rng_state: Mapping[str, Any],
    route_options: Mapping[str, object] | None = None,
) -> LearningRunOptions:
    """Validate the stop controls shared by every trainer and record them.

    Parameters
    ----------
    iterations, candidate_count : int
        Already validated round count and pool size of the calling route.
    max_evaluations : int or None
        Budget for new expensive evaluations. None means no budget.
    allow_repeated_evaluations : bool
        Repetition policy of the run.
    retain_trace : bool
        Whether the result stores the completed-round records.
    initial_rng_state : mapping
        Generator state before the first random draw.
    route_options : mapping, optional
        Route-specific effective settings.

    Returns
    -------
    LearningRunOptions
        The effective controls. The trainer reads its budget from this record.

    Raises
    ------
    ValueError
        If the budget is not a nonnegative integer or None.
    TypeError
        If ``retain_trace`` is not bool.
    """
    if not isinstance(retain_trace, bool):
        raise TypeError("retain_trace must be bool")
    return LearningRunOptions(
        iterations,
        candidate_count,
        _optional_budget(max_evaluations, "max_evaluations"),
        allow_repeated_evaluations,
        retain_trace,
        initial_rng_state,
        route_options,
    )


def _initial_evaluation_count(options: LearningRunOptions, requested: int) -> int:
    """Return how many of ``requested`` initial rows the evaluation budget permits.

    Parameters
    ----------
    options : LearningRunOptions
        Effective budget of the run.
    requested : int
        Positive number of requested initial rows.

    Returns
    -------
    int
        ``min(requested, maximum_evaluations)``, or ``requested`` without an evaluation
        budget.

    Raises
    ------
    ValueError
        If the evaluation budget is zero. Initialization evaluates at least one design
        and fits the first model.
    """
    if options.maximum_evaluations == 0:
        raise ValueError("initialization requires an evaluation")
    if options.maximum_evaluations is None:
        return requested
    return min(requested, options.maximum_evaluations)


def _remaining_evaluations(options: LearningRunOptions, evaluated_rows: int) -> int | None:
    """Return the number of new evaluations the budget still permits.

    Parameters
    ----------
    options : LearningRunOptions
        Effective budget of the run.
    evaluated_rows : int
        New expensive evaluations already made in the current run.

    Returns
    -------
    int or None
        ``maximum_evaluations - evaluated_rows``, or None without an evaluation budget.
        Callers use the value as a slice end, so None keeps every row.
    """
    if options.maximum_evaluations is None:
        return None
    return options.maximum_evaluations - evaluated_rows


def _budget_stop_reason(
    options: LearningRunOptions, evaluated_rows: int
) -> LearningStopReason | None:
    """Return the evaluation-budget stop reason when no evaluation remains, or None.

    Parameters
    ----------
    options : LearningRunOptions
        Effective budget of the run.
    evaluated_rows : int
        New expensive evaluations completed in the current run.

    Returns
    -------
    LearningStopReason or None
        ``EVALUATION_BUDGET`` when no evaluation remains, otherwise None.

    Notes
    -----
    A productive round evaluates at least one new design and then fits the model. It
    can start only while the evaluation budget has at least one row left. The trainers
    count every model fit in ``model_fits`` but do not limit them.
    """
    if options.maximum_evaluations is not None and evaluated_rows >= options.maximum_evaluations:
        return LearningStopReason.EVALUATION_BUDGET
    return None


def _is_final_round(
    options: LearningRunOptions,
    iteration: int,
    evaluated_rows: int,
    new_rows: int,
    *,
    stop_without_progress: bool,
) -> bool:
    """Return whether no further learning round can start after the current round.

    Parameters
    ----------
    options : LearningRunOptions
        Effective iteration count and evaluation budget.
    iteration : int
        One-based current round.
    evaluated_rows : int
        New evaluations before the current round.
    new_rows : int
        Rows that the current round evaluates.
    stop_without_progress : bool
        True for a trainer that stops at its first round without a novel design (the
        Bayesian, SVM, and basic trainers). The top-down trainers pass their
        ``stop_without_progress`` option, which is False by default: they then continue
        after such a round.

    Returns
    -------
    bool
        True when the current round is the last round of the run.

    Notes
    -----
    The trainers decide finality before the update so the snapshot policy can keep the
    final pre-update model. Each trainer truncates a proposal batch to the remaining
    evaluation budget. A budget that is not a multiple of the batch size therefore ends
    with a short batch that spends the budget exactly. The same budget stop rule then
    forbids the next round. This look-ahead applies the stop rule of the next round
    start to the counts after the current round.
    The decision is therefore exact: it never marks a round final when a further
    round runs, and it never misses the last round.
    """
    return (
        iteration == options.iterations
        or (stop_without_progress and new_rows == 0)
        or _budget_stop_reason(options, evaluated_rows + new_rows) is not None
    )


def _response_limits(
    lower_limits: ArrayLike | None,
    upper_limits: ArrayLike | None,
    columns: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Resolve the response limits of a limit-learning trainer.

    Parameters
    ----------
    lower_limits, upper_limits : scalar, array_like, or None
        Inclusive limits, one value or one value per output. An omitted limit leaves its
        side unrestricted: negative infinity for the lower and positive infinity for the
        upper limit. NaN also marks an absent limit on its side.
    columns : int, optional
        Output width. Omission uses the larger number of supplied limit values.

    Returns
    -------
    tuple of ndarray
        Lower and upper limit vectors of length ``columns``.

    Raises
    ------
    ValueError
        If a limit is not real numeric, cannot broadcast to ``columns`` outputs, or a lower
        limit exceeds its upper limit.

    Notes
    -----
    An omitted limit means "no limit" everywhere: in the samplers, the acquisitions, and
    ``classify_designs``. A hidden default threshold, such as zero, would silently
    change the learning target.
    """
    lower_value = -np.inf if lower_limits is None else lower_limits
    upper_value = np.inf if upper_limits is None else upper_limits
    if columns is None:
        columns = max(np.asarray(lower_value).size, np.asarray(upper_value).size, 1)
    lower = np.broadcast_to(_real_numeric_array(lower_value, "lower_limits"), (columns,)).copy()
    upper = np.broadcast_to(_real_numeric_array(upper_value, "upper_limits"), (columns,)).copy()
    lower[np.isnan(lower)] = -np.inf
    upper[np.isnan(upper)] = np.inf
    if np.any(lower > upper):
        raise ValueError("lower_limits must not exceed upper_limits")
    return lower, upper


def _model_training_data(
    model: RetainedPredictionModel,
    name: str = "initial_model",
) -> tuple[FloatArray, FloatArray]:
    """Read aligned finite retained observations from a fitted predictor.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted predictor with readable accepted designs and measures.
    name : str, default="initial_model"
        Parameter name used in error messages.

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
    The function reads the public retained arrays, validates their dimensions and finite
    row pairing, and copies them so validation does not mutate the model.
    """
    designs = model.design_samples
    measures = model.measures
    if designs is None or measures is None:
        raise ValueError(f"{name} must contain fitted training data")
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
        raise ValueError(f"{name} training data must be finite aligned matrices")
    return x.copy(), y.copy()
