# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Count the assignment schemes of a product family with and without a feasibility restriction.

Terms. A product family has ``n`` product variants. They can share component values. An
assignment scheme assigns each variant to one sharing group; the variants of one group share one
component value. A scheme is therefore a set partition of the ``n`` variants. A commonality
pattern (partial-commonality pattern) is one Boolean row of length ``n``; a true entry selects a
variant of one sharing group. A pattern is valid when its variants can share one value.

What a call does. :func:`run` counts, for ``n = 1 ... maximum_variants``:

1. the Bell number ``B(n)``, the number of all assignment schemes, and the bytes of a dense
   matrix with one row per scheme and one 8-byte number per variant;
2. the ``2**n - 1`` nonempty commonality patterns;
3. for each run, random validity labels of the patterns
   (:func:`random_valid_commonality_patterns`) and the number of restricted assignment schemes:
   the schemes whose every group equals a valid pattern.

It skips the enumeration of an ``n`` whose Bell number is above ``maximum_assignments`` or
whose pattern count is above ``maximum_patterns``. It prints one table row per ``n`` as the work
occurs and draws the counts on a logarithmic axis (:func:`plot_assignment_scaling`).

By default, a call records the study in a new ``RESULTS/product_family_scaling/<timestamp>``
folder below the current folder: ``Console Output.txt``, a copy of the console output, the figure
``assignment_scaling.png``, and ``Results.json``, the settings and every count. The file is
replaced after each enumerated ``n`` (a checkpoint with ``complete`` false) and written a last
time with ``complete`` true. After the run folder closes, the call shows the figure.
``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the figure open after the call.

Theory.

1. Bell numbers. ``S(n, k)``, the Stirling number of the second kind, counts the partitions of
   ``n`` labeled variants into exactly ``k`` nonempty groups. The Bell number sums them:
   ``B(n) = S(n, 1) + ... + S(n, n)``. It grows faster than any exponential ``c**n``: ``B(6) =
   203``, ``B(9) = 21147``, and ``B(15) = 1382958545``. Complete enumeration of all schemes is
   therefore possible only for small families.
2. Restricted enumeration. ``designoptpy.sso.family.restricted_assignment_schemes`` builds
   group labels variant by variant (depth-first search) and drops a partial scheme as soon as one
   of its groups cannot grow into an allowed pattern. At a finished scheme, every group must equal
   an allowed pattern exactly. The search therefore visits only schemes that can still succeed,
   which removes most partitions when few patterns are allowed.
3. Validity model. The study uses a random validity model, not a physical feasibility check. A
   group of variants that cannot share one value cannot be part of a larger sharing group either
   (the subset condition of shared-component feasibility). The labels respect this condition:
   smaller patterns are labeled first, and a superset of a failed pattern fails without a draw.
   The accepted fraction is therefore below the configured probability.
4. Memory estimate. ``8 * n * B(n)`` counts 8 bytes per matrix entry. The scheme records of the
   enumeration (tuples) use more.

Limits. The counts come from one random validity model and a finite number of runs. They show
the growth of the counts, not the counts of a real product family. Every singleton pattern is
valid, so every enumerated count is at least 1 (each variant alone).

A bounded call without files, whose result the reader can inspect::

    from examples.research_studies.product_family_scaling import run

    result = run(maximum_variants=8, n_runs=3, results_folder=None, show_figures=False)
    result.bell_counts, result.restricted_counts, result.mean_restricted_counts

Direct execution runs the default study (well under a second of work). ``--no-save`` writes no
file, and ``--no-show`` opens no window. Importing the module runs nothing and does not import
Matplotlib.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso.family import (
    all_commonality_patterns,
    bell_number,
    restricted_assignment_schemes,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Script stem: the run name of ``Results.json`` and the parent folder of the run folders.
_RUN_NAME: Final[str] = "product_family_scaling"
#: Bytes of one matrix entry in the memory estimate (one float64 number).
_BYTES_PER_ENTRY: Final[int] = 8


@dataclass(frozen=True, slots=True, eq=False)
class RandomPatternValidity(ImmutableArrayRecord):
    """Store the random validity labels of commonality patterns and why each label holds.

    Attributes
    ----------
    valid : BoolArray, shape (n_patterns,)
        Accepted patterns, in input row order.
    drawn : BoolArray, shape (n_patterns,)
        Patterns that received one random draw.
    pruned : BoolArray, shape (n_patterns,)
        Patterns rejected without a draw, because they are supersets of a failed pattern. A
        pattern is never both drawn and pruned. A valid pattern selects at most one variant or
        was drawn.
    """

    valid: BoolArray
    drawn: BoolArray
    pruned: BoolArray

    @property
    def number_of_draws(self) -> int:
        """Return the number of random draws of the labeling.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative number of drawn patterns, ``int(drawn.sum())``.
        """
        return int(np.count_nonzero(self.drawn))


def _checked_probability(value: object, name: str) -> float:
    """Return a probability in ``[0, 1]`` as a float, or raise the documented error.

    Parameters
    ----------
    value : object
        Candidate value. A Python or NumPy integer or floating-point number is a real number;
        a Boolean is not.
    name : str
        Argument name used in the error messages.

    Returns
    -------
    float
        ``value`` as a float in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is NaN, infinite, or outside ``[0, 1]``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")
    probability = float(value)
    if not (math.isfinite(probability) and 0.0 <= probability <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1].")
    return probability


def random_valid_commonality_patterns(
    patterns: ArrayLike,
    probability: float,
    *,
    skip_failed_supersets: bool = True,
    rng: np.random.Generator | int | None = None,
) -> RandomPatternValidity:
    """Label commonality patterns valid or invalid at random, smaller patterns first.

    The function orders the rows by increasing number of selected variants. Rows with the same
    count keep their input order (a stable sort). It then labels each row in this order:

    1. With ``skip_failed_supersets``, a row that contains a failed row (every entry of the failed
       row at most the entry of this row) is invalid. It gets no draw and is not added to the
       failed rows. It is pruned.
    2. Else, a row that selects at most one variant is valid without a draw.
    3. Else, the row draws one uniform number ``u`` in ``[0, 1)``. It is valid when
       ``u < probability``. An invalid drawn row is added to the failed rows.

    Parameters
    ----------
    patterns : array_like, shape (n_patterns, n_variants)
        Commonality patterns, one per row: Booleans, or real numbers equal to 0 or 1. Zero rows
        give empty labels. An all-false row selects no variant and is valid without a draw.
    probability : float
        Acceptance probability of one draw, a finite number in ``[0, 1]``. Zero rejects every
        drawn row and one accepts every drawn row.
    skip_failed_supersets : bool, default=True
        Reject a superset of a failed row without a draw. ``False`` draws every row that
        selects two or more variants, independently of the other rows.
    rng : numpy.random.Generator, int, or None, default=None
        Source of the draws, converted once with ``numpy.random.default_rng``. A Generator is
        used directly and advances by one float per drawn row. None uses fresh entropy.

    Returns
    -------
    RandomPatternValidity
        The ``valid``, ``drawn``, and ``pruned`` flags of each row, in input row order.

    Raises
    ------
    TypeError
        If ``probability`` is a Boolean or not a real number, or ``skip_failed_supersets`` is
        not a Boolean.
    ValueError
        If ``patterns`` is not a two-dimensional matrix of Booleans or zeros and ones, or
        ``probability`` is not a finite number in ``[0, 1]``.

    Notes
    -----
    Subset condition: a group of variants that cannot share one component value cannot be part
    of a larger group that shares one. Labeling smaller rows first lets a failed row reject
    every row that contains it. The accepted fraction is therefore below ``probability``; the
    ``drawn`` and ``pruned`` flags show why. With ``skip_failed_supersets=False``, every
    multi-variant row is drawn independently, and the accepted fraction among the drawn rows is
    close to ``probability``.

    The draws consume the generator in the processing order, one float per drawn row, so the
    same seed and the same input give the same labels. Because ``u`` lies in ``[0, 1)``, the
    test ``u < probability`` accepts one draw with the probability ``probability`` exactly,
    also at 0 and 1. The superset tests cost ``O(n_patterns * n_failed * n_variants)``
    operations.
    """
    matrix = np.asarray(patterns)
    numeric = np.issubdtype(matrix.dtype, np.number) and not np.iscomplexobj(matrix)
    if (
        matrix.ndim != 2
        or not (matrix.dtype == np.bool_ or numeric)
        or (numeric and not np.all((matrix == 0) | (matrix == 1)))
    ):
        raise ValueError("patterns must be a two-dimensional matrix of Booleans or zeros and ones.")
    probability = _checked_probability(probability, "probability")
    if not isinstance(skip_failed_supersets, bool):
        raise TypeError("skip_failed_supersets must be a Boolean.")
    rows = matrix.astype(bool)
    generator = np.random.default_rng(rng)

    n_patterns = rows.shape[0]
    counts = rows.sum(axis=1)
    valid = np.zeros(n_patterns, dtype=bool)
    drawn = np.zeros(n_patterns, dtype=bool)
    pruned = np.zeros(n_patterns, dtype=bool)
    # The failed rows fill the top of this matrix in the order they fail.
    failed = np.zeros_like(rows)
    n_failed = 0
    for index in np.argsort(counts, kind="stable"):
        row = rows[index]
        if skip_failed_supersets and n_failed and np.any(np.all(failed[:n_failed] <= row, axis=1)):
            pruned[index] = True
            continue
        if counts[index] <= 1:
            valid[index] = True
            continue
        drawn[index] = True
        if generator.random() < probability:
            valid[index] = True
        else:
            failed[n_failed] = row
            n_failed += 1
    return RandomPatternValidity(valid=valid, drawn=drawn, pruned=pruned)


class ProductFamilyScalingSettings(TypedDict, total=False):
    """Name the study keywords of :func:`run`.

    Each key is a keyword of :func:`run` with the same meaning, except ``rng``: it holds the
    integer seed, ``None`` (fresh entropy), or the text ``"generator"`` for a supplied
    ``numpy.random.Generator``. A generator has no plain-value form, and its state changes
    during the run; ``ProductFamilyScalingResult.initial_rng_state`` keeps its start state. The
    output keywords ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys.
    """

    maximum_variants: int
    n_runs: int
    validity_probability: float
    maximum_assignments: int
    maximum_patterns: int
    rng: int | Literal["generator"] | None


@dataclass(frozen=True, slots=True, eq=False)
class ProductFamilyScalingResult(ImmutableArrayRecord):
    """Store the counts of the product-family scaling study.

    Attributes
    ----------
    settings : ProductFamilyScalingSettings
        Every study keyword after the defaults (see :class:`ProductFamilyScalingSettings`).
    variants : IntArray, shape (k,)
        Variant counts ``1 ... maximum_variants``.
    bell_counts : tuple of int
        Exact Bell number ``B(n)`` of each variant count (Python integers have no size limit).
    estimated_assignment_bytes : tuple of int
        ``8 * n * B(n)``: the bytes of a dense float64 matrix with one row per scheme.
    pattern_counts : tuple of int
        ``2**n - 1``: the nonempty commonality patterns.
    exceeds_assignment_limit : BoolArray, shape (k,)
        True where ``B(n) > maximum_assignments``.
    exceeds_pattern_limit : BoolArray, shape (k,)
        True where ``2**n - 1 > maximum_patterns``.
    restricted_counts : tuple of (tuple of int or None)
        Per variant count: one restricted scheme count per run, or ``None`` when either limit
        flag skipped the enumeration.
    accepted_pattern_counts : tuple of (tuple of int or None)
        Per variant count: the valid patterns of each run, or ``None`` when skipped.
    initial_rng_state : Mapping[str, object]
        Deep copy of ``generator.bit_generator.state`` before the first draw.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` without a run folder.
    elapsed_seconds : float
        Wall time of the call up to the ``Elapsed time`` line, in seconds.
    figure : matplotlib.figure.Figure or None
        The kept figure; ``None`` unless ``keep_figures``.
    """

    settings: ProductFamilyScalingSettings = field(metadata={"immutable": "opaque"})
    variants: IntArray
    bell_counts: tuple[int, ...]
    estimated_assignment_bytes: tuple[int, ...]
    pattern_counts: tuple[int, ...]
    exceeds_assignment_limit: BoolArray
    exceeds_pattern_limit: BoolArray
    restricted_counts: tuple[tuple[int, ...] | None, ...]
    accepted_pattern_counts: tuple[tuple[int, ...] | None, ...]
    initial_rng_state: Mapping[str, object] = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    figure: Figure | None = field(metadata={"immutable": "opaque"})

    @property
    def mean_restricted_counts(self) -> FloatArray:
        """Return the mean restricted scheme count over the runs of each variant count.

        No explicit inputs.

        Returns
        -------
        FloatArray, shape (k,)
            Mean over the runs; NaN where the enumeration was skipped.
        """
        return np.array(
            [
                math.nan if counts is None else float(np.mean(counts))
                for counts in self.restricted_counts
            ]
        )


def _float_or_nan(value: int) -> float:
    """Return an integer as a float64 number, or NaN above the float64 range.

    Parameters
    ----------
    value : int
        Nonnegative integer of any size.

    Returns
    -------
    float
        ``float(value)``, or NaN when ``value`` exceeds the largest float64 number (about
        1.8e308).
    """
    try:
        return float(value)
    except OverflowError:
        return math.nan


def plot_assignment_scaling(result: ProductFamilyScalingResult) -> Figure:
    """Draw the Bell counts and the mean restricted counts against the variant count.

    The y axis is logarithmic. Line ``"bell"`` (solid, circles, blue) holds the Bell counts as
    float64 numbers; a Bell count above the float64 range (first at ``n = 219``) is drawn as
    NaN, so it has no point, and the console keeps the exact value. Line ``"restricted"``
    (dashed, squares, cyan with a darker outline) holds the mean restricted count of the runs; a
    skipped variant count is NaN and leaves a gap.

    Parameters
    ----------
    result : ProductFamilyScalingResult
        Study result with at least one variant count.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. It is a pyplot figure: pyplot keeps it registered until
        ``matplotlib.pyplot.close(figure)``.

    Raises
    ------
    ValueError
        If the result holds no variant count.

    Notes
    -----
    The two lines have no good or bad meaning, so they use item colors. Each line has its own
    line style and marker, so the lines stay apart in grayscale print. The x ticks are integers
    (``MaxNLocator(integer=True)``: every integer for a small family, at most 11 ticks
    otherwise). When drawing fails, the function closes the figure and raises the error again.
    """
    if result.variants.size == 0:
        raise ValueError("the scaling result holds no variant count to plot.")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from designoptpy.core.plotting.style import (
        ITEM_LINESTYLES,
        darker_color,
        figure_style,
        is_light_color,
        item_color,
    )

    probability = result.settings.get("validity_probability", math.nan)
    n_runs = result.settings.get("n_runs", 0)
    figure: Figure | None = None
    try:
        with plt.rc_context(figure_style()):
            figure, axes = plt.subplots(layout="constrained")
            axes.set_yscale("log")
            series = (
                ("bell", "Bell count", "o", [_float_or_nan(count) for count in result.bell_counts]),
                (
                    "restricted",
                    "Restricted count (mean of runs)",
                    "s",
                    result.mean_restricted_counts.tolist(),
                ),
            )
            for index, (gid, label, marker, values) in enumerate(series):
                color = item_color(index)
                axes.plot(
                    result.variants,
                    np.asarray(values, dtype=float),
                    linestyle=ITEM_LINESTYLES[index],
                    marker=marker,
                    color=color,
                    markeredgecolor=darker_color(color, 0.6) if is_light_color(color) else color,
                    label=label,
                    gid=gid,
                )
            axes.xaxis.set_major_locator(MaxNLocator(integer=True))
            axes.set_xlabel("Product variants")
            axes.set_ylabel("Assignment count")
            axes.grid(True, which="both", alpha=0.3)
            axes.legend(loc="upper left")
            axes.set_title(
                f"Validity probability {probability:g}, {n_runs} run{'s' if n_runs != 1 else ''}"
            )
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    return figure


def _run_mean(counts: tuple[int, ...] | None) -> str:
    """Return the mean of one count tuple with one decimal, or ``-`` for a skipped entry.

    Parameters
    ----------
    counts : tuple of int or None
        Counts of the runs, or ``None``.

    Returns
    -------
    str
        ``f"{mean:.1f}"`` or ``"-"``.
    """
    return "-" if counts is None else f"{np.mean(counts):.1f}"


def _skip_status(assignment_limit: bool, pattern_limit: bool) -> str:
    """Return the status text of one table row.

    Parameters
    ----------
    assignment_limit : bool
        True when the Bell count is above the assignment limit.
    pattern_limit : bool
        True when the pattern count is above the pattern limit.

    Returns
    -------
    str
        ``"enumerated"`` or the reason of the skip.
    """
    if assignment_limit and pattern_limit:
        return "skipped: Bell count and pattern count above their limits"
    if assignment_limit:
        return "skipped: Bell count above the assignment limit"
    if pattern_limit:
        return "skipped: pattern count above the pattern limit"
    return "enumerated"


def _state_json_value(value: object) -> RunResultsValue:
    """Return the JSON form of one NumPy integer array or integer of a bit-generator state.

    ``json.dumps`` calls this function (its ``default`` hook) for each value that has no JSON
    form of its own.

    Parameters
    ----------
    value : object
        A value of ``generator.bit_generator.state`` that is not a plain Python value. The
        states of NumPy's MT19937, Philox, and SFC64 bit generators hold unsigned integer
        arrays. A NumPy integer scalar is accepted too.

    Returns
    -------
    RunResultsValue
        An integer array as nested lists of Python integers with the same shape, or a NumPy
        integer as a Python integer. Python integers have no size limit and JSON writes them
        digit by digit, so the text keeps every bit.

    Raises
    ------
    TypeError
        If ``value`` is neither a NumPy integer array nor a NumPy integer (the error that
        ``json.dumps`` expects from its hook).

    Notes
    -----
    The state setters of the bit generators accept lists for their arrays, so
    ``generator.bit_generator.state = json.loads(text)`` replays the stream exactly.
    """
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
        integers: RunResultsValue = value.tolist()
        return integers
    if isinstance(value, np.integer):
        return int(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _scaling_results(
    variants: IntArray,
    bell_counts: list[int | None],
    assignment_bytes: list[int | None],
    pattern_counts: list[int | None],
    assignment_flags: list[bool | None],
    pattern_flags: list[bool | None],
    restricted_counts: list[tuple[int, ...] | None],
    accepted_counts: list[tuple[int, ...] | None],
    initial_rng_state: Mapping[str, object],
    *,
    complete: bool,
) -> dict[str, RunResultsValue]:
    """Return the ``results`` mapping of ``Results.json`` for the counts so far.

    Parameters
    ----------
    variants : IntArray, shape (k,)
        Every variant count of the study.
    bell_counts, assignment_bytes, pattern_counts : list of int or None
        One entry per variant count; ``None`` for a variant count not reached yet.
    assignment_flags, pattern_flags : list of bool or None
        The two limit flags of each variant count; ``None`` when not reached yet.
    restricted_counts, accepted_counts : list of (tuple of int or None)
        Counts per run; ``None`` for a skipped or not reached variant count.
    initial_rng_state : Mapping[str, object]
        Generator state before the first draw.
    complete : bool
        True for the final document, False for a checkpoint.

    Returns
    -------
    dict[str, RunResultsValue]
        The plain ``results`` mapping. ``initial_rng_state`` is JSON text with sorted keys,
        because a bit-generator state holds a key named ``state``, which the results writer
        reserves. The text keeps the exact integers, also the 128-bit integers of PCG64 and
        the integer arrays of MT19937, Philox, and SFC64 (as lists; :func:`_state_json_value`).
        ``generator.bit_generator.state = json.loads(text)`` restores the start state.
    """
    return {
        "complete": complete,
        "variants": [int(n) for n in variants],
        "bell_counts": list(bell_counts),
        "estimated_assignment_bytes": list(assignment_bytes),
        "pattern_counts": list(pattern_counts),
        "exceeds_assignment_limit": list(assignment_flags),
        "exceeds_pattern_limit": list(pattern_flags),
        "restricted_counts": [None if item is None else list(item) for item in restricted_counts],
        "accepted_pattern_counts": [
            None if item is None else list(item) for item in accepted_counts
        ],
        "initial_rng_state": json.dumps(
            initial_rng_state, sort_keys=True, default=_state_json_value
        ),
    }


def _close_figure(figure: Figure | None) -> None:
    """Close one pyplot figure, if any.

    Parameters
    ----------
    figure : matplotlib.figure.Figure or None
        Figure to close; ``None`` does nothing.

    Returns
    -------
    None
        No return value.
    """
    if figure is not None:
        import matplotlib.pyplot as plt

        plt.close(figure)


def run(
    *,
    maximum_variants: int = 6,
    n_runs: int = 1,
    validity_probability: float = 0.5,
    maximum_assignments: int = 5000,
    maximum_patterns: int = 10000,
    rng: np.random.Generator | int | None = 7,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ProductFamilyScalingResult:
    """Count all and restricted assignment schemes of product families with 1 to n variants.

    For each variant count ``n``, the function computes the Bell number, the byte estimate, and
    the pattern count, and sets the two limit flags. Without a flag, it builds every nonempty
    pattern (:func:`designoptpy.sso.family.all_commonality_patterns`) and, for each run, labels
    the patterns (:func:`random_valid_commonality_patterns`, with failed-superset pruning) and
    counts the restricted schemes of the valid patterns. It prints one table row per ``n`` with
    the columns ``Variants``, ``Bell count``, ``Assignment bytes``, ``Patterns``, ``Accepted
    patterns``, ``Restricted count``, and ``Status`` (``enumerated`` or the reason of the skip).
    The accepted and restricted columns are the means over the runs, or ``-`` for a skipped
    ``n``. The function then draws the figure (when it is saved, shown, or kept), prints
    ``Elapsed time: <t> s.``, and writes ``Results.json``.

    Parameters
    ----------
    maximum_variants : int, default=6
        Positive largest variant count.
    n_runs : int, default=1
        Positive number of random labelings per variant count.
    validity_probability : float, default=0.5
        Acceptance probability of one draw before pruning, a finite number in ``[0, 1]``.
    maximum_assignments : int, default=5000
        Positive largest Bell count to enumerate.
    maximum_patterns : int, default=10000
        Positive largest pattern count ``2**n - 1`` to enumerate.
    rng : numpy.random.Generator, int, or None, default=7
        Source of every draw, converted once with ``numpy.random.default_rng``: a Generator
        (used directly; it advances), a nonnegative integer seed, or None for fresh entropy.
        The fixed default seed gives a reproducible default table. The function does not change
        NumPy's global random state.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/product_family_scaling/<timestamp>``. A
        relative path starts at the current folder. The run folder receives ``Console
        Output.txt``, ``assignment_scaling.png``, and ``Results.json`` (the settings and every
        count; replaced after each enumerated ``n``). None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes and wait until the user closes its window
        (without ``keep_figures``).
    keep_figures : bool, default=False
        Keep the figure open after the call and return it. With ``show_figures``, the window
        opens without waiting.

    Returns
    -------
    ProductFamilyScalingResult
        The counts, the limit flags, the generator start state, the run folder, the time, and
        the kept figure.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean or a float is not one), ``validity_probability``
        is not a real number, ``rng`` is not a Generator, an integer, or None, or
        ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If a count is below 1, ``validity_probability`` is outside ``[0, 1]``, or ``rng`` is a
        negative integer. Every check runs before the run folder exists.

    Notes
    -----
    The enumeration has no budget. Its count is at most ``B(n) <= maximum_assignments``, so it
    always completes; an incomplete enumeration would be a defect and raises
    ``AssertionError``. Each singleton pattern is valid, so each enumerated count is at least 1.
    With ``validity_probability=1`` every pattern is valid and the restricted count equals
    ``B(n)``; with 0 only the singletons are valid and the count is 1.
    """
    started = time.perf_counter()
    maximum_variants = validate_integer(maximum_variants, "maximum_variants", minimum=1)
    n_runs = validate_integer(n_runs, "n_runs", minimum=1)
    maximum_assignments = validate_integer(maximum_assignments, "maximum_assignments", minimum=1)
    maximum_patterns = validate_integer(maximum_patterns, "maximum_patterns", minimum=1)
    probability = _checked_probability(validity_probability, "validity_probability")
    if rng is not None and not isinstance(rng, np.random.Generator):
        rng = validate_integer(rng, "rng", minimum=0)
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean.")

    settings: ProductFamilyScalingSettings = {
        "maximum_variants": maximum_variants,
        "n_runs": n_runs,
        "validity_probability": probability,
        "maximum_assignments": maximum_assignments,
        "maximum_patterns": maximum_patterns,
        "rng": "generator" if isinstance(rng, np.random.Generator) else rng,
    }
    generator = np.random.default_rng(rng)
    initial_rng_state: Mapping[str, object] = copy.deepcopy(generator.bit_generator.state)

    variants = np.arange(1, maximum_variants + 1, dtype=np.int64)
    bell_counts: list[int | None] = [None] * maximum_variants
    assignment_bytes: list[int | None] = [None] * maximum_variants
    pattern_counts: list[int | None] = [None] * maximum_variants
    assignment_flags: list[bool | None] = [None] * maximum_variants
    pattern_flags: list[bool | None] = [None] * maximum_variants
    restricted_counts: list[tuple[int, ...] | None] = [None] * maximum_variants
    accepted_counts: list[tuple[int, ...] | None] = [None] * maximum_variants
    figure: Figure | None = None
    figures_used = results_folder is not None or show_figures or keep_figures
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(_RUN_NAME, results_folder=Path(results_folder))
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        print(
            f"Product-family assignment scaling: validity probability {probability:g}, "
            f"{n_runs} runs, at most {maximum_patterns} patterns, at most "
            f"{maximum_assignments} assignments.",
            flush=True,
        )
        print(
            f"{'Variants':>8}  {'Bell count':>12}  {'Assignment bytes':>16}  {'Patterns':>8}  "
            f"{'Accepted patterns':>17}  {'Restricted count':>16}  Status",
            flush=True,
        )
        for index, n in enumerate(range(1, maximum_variants + 1)):
            bell = bell_number(n)
            n_patterns = 2**n - 1
            bell_counts[index] = bell
            assignment_bytes[index] = _BYTES_PER_ENTRY * n * bell
            pattern_counts[index] = n_patterns
            assignment_flags[index] = bell > maximum_assignments
            pattern_flags[index] = n_patterns > maximum_patterns
            skipped = bell > maximum_assignments or n_patterns > maximum_patterns
            if not skipped:
                patterns = all_commonality_patterns(n)
                restricted: list[int] = []
                accepted: list[int] = []
                for _ in range(n_runs):
                    labels = random_valid_commonality_patterns(patterns, probability, rng=generator)
                    enumeration = restricted_assignment_schemes(patterns[labels.valid])
                    # Without a budget the search always completes; its count is at most B(n).
                    assert enumeration.complete, "an unbudgeted enumeration must complete"
                    restricted.append(len(enumeration.schemes))
                    accepted.append(int(np.count_nonzero(labels.valid)))
                restricted_counts[index] = tuple(restricted)
                accepted_counts[index] = tuple(accepted)
            print(
                f"{n:>8d}  {bell:>12d}  {_BYTES_PER_ENTRY * n * bell:>16d}  {n_patterns:>8d}  "
                f"{_run_mean(accepted_counts[index]):>17}  "
                f"{_run_mean(restricted_counts[index]):>16}  "
                f"{_skip_status(bell > maximum_assignments, n_patterns > maximum_patterns)}",
                flush=True,
            )
            if run_folder is not None and not skipped:
                # Checkpoint: the file always holds every finished variant count.
                write_run_results(
                    run_folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=time.perf_counter() - started,
                    settings=settings,
                    results=_scaling_results(
                        variants,
                        bell_counts,
                        assignment_bytes,
                        pattern_counts,
                        assignment_flags,
                        pattern_flags,
                        restricted_counts,
                        accepted_counts,
                        initial_rng_state,
                        complete=False,
                    ),
                )
        result = ProductFamilyScalingResult(
            settings=settings,
            variants=variants,
            bell_counts=tuple(int(count) for count in bell_counts if count is not None),
            estimated_assignment_bytes=tuple(
                int(count) for count in assignment_bytes if count is not None
            ),
            pattern_counts=tuple(int(count) for count in pattern_counts if count is not None),
            exceeds_assignment_limit=np.array(assignment_flags, dtype=bool),
            exceeds_pattern_limit=np.array(pattern_flags, dtype=bool),
            restricted_counts=tuple(restricted_counts),
            accepted_pattern_counts=tuple(accepted_counts),
            initial_rng_state=initial_rng_state,
            run_folder=run_folder,
            elapsed_seconds=time.perf_counter() - started,
            figure=None,
        )
        try:
            if figures_used:
                import matplotlib.pyplot as plt

                from designoptpy.core.plotting.figures import save_figure

                # Interactive mode would display the figure when it is created, also without a
                # window request; plt.ioff() turns it off for the drawing.
                with plt.ioff():
                    figure = plot_assignment_scaling(result)
                if run_folder is not None:
                    save_figure(figure, run_folder / "assignment_scaling.png")
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                write_run_results(
                    run_folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=elapsed,
                    settings=settings,
                    results=_scaling_results(
                        variants,
                        bell_counts,
                        assignment_bytes,
                        pattern_counts,
                        assignment_flags,
                        pattern_flags,
                        restricted_counts,
                        accepted_counts,
                        initial_rng_state,
                        complete=True,
                    ),
                )
        except BaseException:
            # A failed call returns no figure, so the figure that it created does not stay open.
            _close_figure(figure)
            raise
    # Show the figure after the run folder closes; while it is open, the run folder captures
    # the console output of the process.
    if figure is not None:
        import matplotlib.pyplot as plt

        try:
            if show_figures:
                # A blocking show returns when the user closes the window.
                plt.show(block=not keep_figures)
        except BaseException:
            _close_figure(figure)
            raise
        if not keep_figures:
            _close_figure(figure)
            figure = None
    return replace(result, elapsed_seconds=elapsed, figure=figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Count the assignment schemes of product families, record the study below RESULTS "
            "in the current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
