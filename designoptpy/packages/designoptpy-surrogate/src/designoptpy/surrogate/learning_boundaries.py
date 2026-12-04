# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Input checks, mapping-output rules, and round rules shared by the learning trainers.

Every learning trainer evaluates expensive designs in rounds. This module holds the rules
that all trainers share, so that every trainer treats responses, repeats, and budgets alike.

Responses. A mapping returns performance and physical feasibility measures; either can be
absent, and absent is not zero. NaN is an unknown response and always raises an error. Signed
infinity is an explicit requirement signal, for example for a design that a failed analysis
rejects. The records keep it. A regression model gives no information from an infinite row,
so its complete-case filter leaves the row out of the fit (see
:mod:`designoptpy.surrogate.model_protocols`). One rejected design therefore does not end a
run; only a fit or update batch without any finite row raises.

Measure selector. The ``measure_choice`` argument of a trainer selects the measures that it
learns. ``"performance"``, ``"solution"``, and ``1`` select the performance measures.
``"physical-feasibility"`` and ``2`` select the physical feasibility measures. Names ignore
case, hyphens, and underscores, so ``"PHYSICAL_FEASIBILITY"`` is accepted. This rule is
wider than the choice-name rule of :mod:`designoptpy.core.choices`. Booleans, other
integers, and other names raise ``ValueError``. Option and result records store the
canonical form: the listed name, or the integer unchanged.

Evaluation ledger. The ledger holds the coordinates of every design evaluated in the run.
Exact coordinate equality identifies a known design; nearby coordinates stay distinct. A
novel design is a proposal that the ledger does not contain. Unless repeats are allowed, a
round evaluates only the first copy of each novel design.

Budget. ``max_evaluations`` counts new expensive evaluations. A round starts only while at
least one evaluation remains, and the last batch is truncated to spend the budget exactly.
Model fits are counted but not limited. The same rule decides, before the model update,
whether a round is the final round, so that a trainer can keep the final pre-update model.
:class:`LearningStopReason` names the rule that stopped a run.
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
    """Rule that stopped an active-learning run, reported in ``stop_reason`` of every result.

    The first rule that applies stops the run. The values are strings, so
    ``result.stop_reason == "evaluation-budget"`` holds.

    Attributes
    ----------
    ITERATIONS_COMPLETED
        Every requested round ran.
    EVALUATION_BUDGET
        ``max_evaluations`` left no new expensive evaluation for another round.
    NO_NOVEL_DESIGNS
        :func:`~designoptpy.surrogate.top_down.train_top_down` received an empty initial
        design matrix. In the Bayesian, support vector machine (SVM), and basic
        ``train_active`` trainers, also a round that found no novel design. In the top-down
        trainers, also such a round when ``stop_without_progress`` is True.

    Notes
    -----
    The Bayesian, SVM, and basic trainers stop at their first round without a novel design,
    also when it is the last round. Their next round would draw the same kind of proposal from
    the same model, so it is unlikely to find a novel design. The top-down trainers alternate
    their samplers and draw new starts or pools each round, so a later round can still find a
    novel design. By default they continue, and a run ends by the iteration count or the budget.
    ``stop_without_progress=True`` saves the later acquisition work, at the risk of missing
    designs that a later round would find.
    """

    ITERATIONS_COMPLETED = "iterations-completed"
    EVALUATION_BUDGET = "evaluation-budget"
    NO_NOVEL_DESIGNS = "no-novel-designs"


class BoxSamplingFunction(Protocol):
    """Callable that draws designs inside an axis-aligned box."""

    def __call__(
        self,
        design_space: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> FloatArray:
        """Return a batch of finite designs inside the box.

        Parameters
        ----------
        design_space : Box
            Inclusive design domain.
        number_samples : int
            Number of rows, at least 1.
        rng : numpy.random.Generator
            Random source. The caller owns it and sets its state.
        **options : object
            Sampler-specific controls.

        Returns
        -------
        ndarray of shape (number_samples, design_space.dimension)
            Finite designs inside the box.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class BottomUpEvaluation(ImmutableArrayRecord):
    """Validated outputs of one bottom-up mapping evaluation.

    Parameters
    ----------
    performance, physical_feasibility : ndarray of shape (n_samples, n_outputs) or None
        Real response matrices without NaN. Signed infinity can occur (see the module
        docstring). None marks absent measures, not a zero response.
    metadata : object or None, default=None
        Additional data returned by the mapping. Arrays and ordinary containers (dictionaries,
        lists, tuples) are stored as snapshots; other objects keep their identity.
    """

    performance: FloatArray | None
    physical_feasibility: FloatArray | None
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LearningRunOptions(ImmutableArrayRecord):
    """Effective run controls of a trainer, kept in the result for every history mode.

    Parameters
    ----------
    iterations, candidate_count : int
        Requested rounds and pool size. ``candidate_count`` is 0 for a route without a pool.
    maximum_evaluations : int or None
        Budget of new expensive evaluations. None means no budget.
    allow_repeated_evaluations : bool
        Whether the run evaluates known designs again.
    retain_trace : bool
        Whether the result stores the completed-round records.
    initial_rng_state : mapping
        Read-only random-generator state before the first draw.
    route_options : mapping or None, default=None
        Effective route-specific configuration and callback options.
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
    """Return ``name`` case folded, without ``-`` and ``_``."""
    return name.casefold().replace("-", "").replace("_", "")


def _canonical_measure_choice(measure_choice: str | int) -> str | int:
    """Return the performance or physical feasibility selector in its canonical form.

    Parameters
    ----------
    measure_choice : str or int
        Measure selector, as stated in the module docstring ("Measure selector").

    Returns
    -------
    str or int
        The canonical name, for example ``"physical-feasibility"`` for
        ``"PHYSICAL_FEASIBILITY"``, or the integer unchanged.

    Raises
    ------
    ValueError
        If ``measure_choice`` is a Boolean, another integer, or another name. The message lists
        the canonical names.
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
    """Return True for a performance selector and False for physical feasibility.

    Raises
    ------
    ValueError
        As stated in :func:`_canonical_measure_choice`.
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

    The function calls ``mapping.response(designs)`` if the mapping has it, else
    ``mapping(designs)``. It validates both supplied measure groups before the caller selects
    one.

    Parameters
    ----------
    mapping : BottomUpMapping or callable
        Mapping whose result :func:`designoptpy.core.coerce_mapping_result` accepts.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated finite designs.
    allow_infinite : bool, default=False
        True keeps signed infinite responses in both measures; False rejects them.

    Returns
    -------
    BottomUpEvaluation
        Measures with one row per design. None marks an absent measure.

    Raises
    ------
    TypeError
        If the result has none of the forms that ``coerce_mapping_result`` accepts.
    ValueError
        If the tuple structure, numeric type, or row count is invalid, a value is NaN, or a
        value is infinite with ``allow_infinite=False``.
    """

    raw = mapping.response(designs) if hasattr(mapping, "response") else mapping(designs)
    result = coerce_mapping_result(raw, designs.shape[0], finite=not allow_infinite)
    return BottomUpEvaluation(result.performance, result.physical_feasibility, result.metadata)


def _chosen_measure(evaluation: BottomUpEvaluation, use_performance: bool) -> FloatArray:
    """Select the performance or physical feasibility measures of an evaluation.

    Parameters
    ----------
    evaluation : BottomUpEvaluation
        Validated mapping outputs.
    use_performance : bool
        True selects ``performance``; False selects ``physical_feasibility``.

    Returns
    -------
    ndarray of shape (n_samples, n_outputs)
        The selected matrix, unchanged. It can hold signed infinity, but no NaN.

    Raises
    ------
    ValueError
        If the mapping did not return the selected measures.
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
    """Evaluate a regression measure callback and validate its result.

    Parameters
    ----------
    function : callable
        Measure callback of ``train_active`` or ``train_top_down``.
    designs : ndarray of shape (n_samples, n_dimensions)
        Validated designs.
    columns : int or None, default=None
        Required output count. None accepts any count.

    Returns
    -------
    ndarray of shape (n_samples, n_outputs)
        Responses without NaN; signed infinity can occur. A vector becomes one column.

    Raises
    ------
    ValueError
        If the result is not real, has the wrong shape, or holds NaN.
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
    """Validate designs against the dimension and inclusive bounds of a box.

    Parameters
    ----------
    sample : array_like
        Real design matrix with at least one row.
    design_space : Box
        Inclusive domain and required design width.
    expected_rows : int or None, default=None
        Required row count. None accepts any positive count.
    source : str, default="sampling function"
        Origin of the designs, for the error message.

    Returns
    -------
    ndarray of float64, shape (n_samples, design_space.dimension)

    Raises
    ------
    ValueError
        If the type, shape, row count, finiteness, or box membership is invalid.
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
    """Draw ``count`` designs with ``sampler(box, count, rng, **options)`` and validate them.

    The check runs before any expensive evaluation.

    Parameters
    ----------
    sampler : BoxSamplingFunction
        Box sampler.
    box : Box
        Inclusive sampling domain.
    count : int
        Number of rows, at least 1.
    rng : numpy.random.Generator
        Random source for the sampler.
    options : mapping or None, default=None
        Keyword arguments for the sampler.

    Returns
    -------
    ndarray of float64, shape (count, box.dimension)
        Finite designs inside the box.

    Raises
    ------
    ValueError
        As stated in :func:`_validate_box_sample`.
    """
    return _validate_box_sample(
        sampler(box, count, rng, **dict(options or {})),
        box,
        expected_rows=count,
    )


def _existing_rows(proposed: FloatArray, existing: FloatArray) -> BoolArray:
    """Mark the proposed rows that equal a known row exactly.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Finite proposed designs.
    existing : ndarray of shape (n_existing, n_dimensions)
        Finite known designs.

    Returns
    -------
    ndarray of bool, shape (n_proposed,)
        True where a proposed row equals a known row in every coordinate. ``0.0`` and
        ``-0.0`` are equal.

    Notes
    -----
    An all-pairs comparison would allocate an ``n_proposed * n_existing * n_dimensions`` array.
    Instead, a column prefilter keeps only the rows whose value in each column occurs in the
    same column of ``existing``; equal rows pass every column, so it cannot drop a match. For a
    continuous random pool, few rows survive the first column. A set of tuple keys then tests
    the remaining rows exactly.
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
        Finite rows.

    Returns
    -------
    ndarray of bool, shape (n_rows,)
        True for the first occurrence of each distinct row in row order. ``0.0`` and ``-0.0``
        are equal.

    Notes
    -----
    A row-wise sort of all rows is costly. Instead, a column prefilter keeps only the rows
    whose value in each column occurs at least twice among the kept rows; copies of a row pass
    every column, so it cannot drop a repeat. For a continuous random pool, few rows survive
    the first column. A row-wise ``numpy.unique`` then finds the first copy among the
    remaining rows. All copies remain, so that copy is also the first in ``values``.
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
    """Return a new array with the first copy of each distinct row, in the original order.

    The equality rule is that of :func:`_first_occurrence_mask`.
    """
    return values[_first_occurrence_mask(values)]


def _validated_evaluation_ledger(value: ArrayLike | None, design_space: Box) -> FloatArray:
    """Read the evaluation ledger that a trainer passes to a candidate strategy or a sampler.

    Parameters
    ----------
    value : array_like of shape (n_known, design_space.dimension) or None
        Finite coordinates of earlier evaluations. None gives an empty ledger.
    design_space : Box
        Current proposal box. Only its dimension is used, so ledger rows outside a narrowed
        box stay known.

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
    The ledger has coordinates only, no responses, so it cannot supply a surrogate fit. It can
    hold rows that a fit removed.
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
    """Keep the proposals that are eligible for expensive evaluation.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Proposed designs in selection order.
    known : ndarray of shape (n_known, n_dimensions)
        Evaluation ledger.
    allow_repeats : bool
        True keeps known and repeated proposals.

    Returns
    -------
    ndarray of shape (n_eligible, n_dimensions)
        A new array. With repeats, every proposed row. Without repeats, the first copy of each
        novel row. Both keep the proposal order.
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
    """Choose the proposals that a learning round evaluates.

    Without repeats, the function keeps the first copy of each novel row. It then truncates
    the rows to the remaining budget.

    Parameters
    ----------
    proposed : ndarray of shape (n_proposed, n_dimensions)
        Proposals of one round, in selection order.
    known : ndarray of shape (n_known, n_dimensions)
        Evaluation ledger before this round.
    allow_repeats : bool
        True keeps repeated and known proposals.
    remaining_evaluations : int or None
        Remaining budget. None means no budget.

    Returns
    -------
    rows : ndarray of int
        Indices of the proposals to evaluate, in proposal order. Indices let a caller keep
        other per-proposal arrays aligned.
    known_count : int
        Without repeats, the number of distinct proposals that the ledger contains; the round
        skips them. With repeats, the number of evaluated rows that the ledger contains. This
        count excludes rows that the budget drops, because they are not evaluated.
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
        Number of rows to draw, at least 1.
    generator : numpy.random.Generator
        Random source for the sampler.
    options : mapping or None
        Keyword arguments for the sampler.
    allow_repeats : bool
        True keeps repeated rows.

    Returns
    -------
    ndarray of shape (n_selected, region.dimension)
        Validated rows, ``1 <= n_selected <= count``. Without repeats, the first copy of each
        distinct row in draw order. Dropped copies use no budget.
    """
    proposals = _draw_box_sample(sampler, region, count, generator, options)
    return _eligible_evaluation_rows(
        proposals, np.empty((0, region.dimension), dtype=np.float64), allow_repeats
    )


def _optional_budget(value: int | None, name: str) -> int | None:
    """Return ``value`` unchanged if it is None or an integer of at least 0.

    Raises
    ------
    ValueError
        If ``value`` is a Boolean, not an integer, or negative. The message names ``name``.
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
        Validated round count and pool size of the calling route.
    max_evaluations : int or None
        Budget of new expensive evaluations. None means no budget.
    allow_repeated_evaluations : bool
        Repetition policy of the run.
    retain_trace : bool
        Whether the result stores the completed-round records.
    initial_rng_state : mapping
        Generator state before the first random draw.
    route_options : mapping or None, default=None
        Route-specific effective settings.

    Returns
    -------
    LearningRunOptions
        The effective controls. The trainer reads its budget from this record.

    Raises
    ------
    ValueError
        If the budget is not None or an integer of at least 0.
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
    """Return how many of ``requested`` initial rows the budget permits.

    Returns
    -------
    int
        ``min(requested, maximum_evaluations)``, or ``requested`` without a budget.

    Raises
    ------
    ValueError
        If the budget is zero, because initialization must evaluate at least one design to fit
        the first model.
    """
    if options.maximum_evaluations == 0:
        raise ValueError("initialization requires an evaluation")
    if options.maximum_evaluations is None:
        return requested
    return min(requested, options.maximum_evaluations)


def _remaining_evaluations(options: LearningRunOptions, evaluated_rows: int) -> int | None:
    """Return the number of new evaluations that the budget still permits, or None without a budget.

    Callers use the value as a slice end, so None keeps every row.
    """
    if options.maximum_evaluations is None:
        return None
    return options.maximum_evaluations - evaluated_rows


def _budget_stop_reason(
    options: LearningRunOptions, evaluated_rows: int
) -> LearningStopReason | None:
    """Return ``EVALUATION_BUDGET`` when no evaluation remains, else None.

    A round evaluates at least one new design before it fits the model, so it can start only
    while one evaluation remains.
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
    """Return whether no further round can start after the current round.

    Parameters
    ----------
    options : LearningRunOptions
        Effective iteration count and budget.
    iteration : int
        One-based current round.
    evaluated_rows : int
        New evaluations before the current round.
    new_rows : int
        Rows that the current round evaluates.
    stop_without_progress : bool
        True if the trainer stops at a round without a novel design (see
        :class:`LearningStopReason`).

    Returns
    -------
    bool
        True when the current round is the last round of the run.

    Notes
    -----
    The function applies the start rule of the next round to the counts after the current
    round. The rounds truncate their batches to the remaining budget, so this look-ahead is
    exact: it never marks a round final when a further round runs, and never misses the last
    round.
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
        Inclusive limits, one value or one value per output. None or NaN leaves that side
        unrestricted (-inf for lower, +inf for upper).
    columns : int or None, default=None
        Output width. None uses the larger number of supplied limit values.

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
    An absent limit means "no limit" in the samplers, the acquisitions, and
    ``classify_designs``. A hidden default threshold, such as zero, would change the learning
    target without notice.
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
    """Read the accepted training observations of a fitted model as independent copies.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted model with readable accepted designs and measures.
    name : str, default="initial_model"
        Parameter name for the error messages.

    Returns
    -------
    tuple of ndarray
        Copies of (designs, measures) with the same positive row count. A response vector
        becomes one column. The copies keep later validation from changing the model.

    Raises
    ------
    ValueError
        If the observations are unavailable, nonnumeric, empty, not finite, or unpaired.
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
