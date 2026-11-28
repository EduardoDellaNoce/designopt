# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sample the benchmark catalogue, summarize each output, and plot every benchmark.

The problem: each benchmark of ``BENCHMARK_REGISTRY`` maps designs in a box to one or more
outputs, and each output has inclusive requirement limits. A design is good when every output
lies within its limits, and bad otherwise. Before a benchmark serves a study, a reader wants to
know its output ranges, the share of good designs, and the shape of the good region. This
module samples each selected benchmark over its design space and reports these facts.

Sampling plan. A budget ``B`` sets the evaluated rows of a benchmark with ``d`` variables:

- One variable: a complete grid of ``B`` points (policy ``complete-grid``).
- Two variables: the largest complete Cartesian grid within the budget, ``n1 = floor(sqrt(B))``
  levels of coordinate 1 and ``n2 = floor(B / n1)`` levels of coordinate 2 (policy
  ``complete-cartesian-grid``). The product never exceeds the budget, and the unused budget
  stays unused. For example, the budget 7 gives a 2 by 3 grid of six rows. The record reports
  both the requested budget and the evaluated rows.
- Three or more variables: ``B`` independent uniform random rows (policy
  ``independent-uniform``). A full grid would grow exponentially with ``d``.

A grid axis with two or more levels spans both bounds evenly. An axis with one level uses the
midpoint of its bounds, so a one-row grid is the midpoint of the domain.

Bounded memory. The function evaluates the rows in batches of at most ``batch_size`` rows,
so a million rows never sit in memory together. Every evaluated row enters the extrema, the
good and bad counts, and the mean and standard deviation of each output. The record keeps at
most ``max_retained_points`` rows, the retained rows, at evenly spaced positions of the whole
sample. They serve the figures, so a projection still covers the whole domain. The mean and the
standard deviation merge exactly from the batches. The median needs every value at once, so it
is reported only when every evaluated row is retained; otherwise it is unavailable (``None``,
``n/a`` in the table). The record never estimates it from the retained rows, because the
retained rows are a subset of the evaluation order, not of the sorted values.

A run of :func:`run` does the following:

1. It prints ``Run folder: <path>`` and then the statistics table. The header comes first, and
   the rows of each benchmark appear as soon as that benchmark is evaluated.
2. It draws one view per benchmark output kind: a curve for one variable, a surface (when the
   retained rows form a complete grid with two levels per axis) and a good and bad projection
   for two variables, and a three-panel 3-D view of the first three coordinates for three or
   more variables. ``output_index`` selects the displayed output. The good and bad labels
   always use every output requirement.
3. It saves the figures, ``benchmark_summaries.json`` with every summary and the options, and
   one ``<key>_retained.npz`` file per benchmark with its retained rows, in a new
   ``RESULTS/visualize_benchmark_functions/<timestamp>`` folder below the current folder.
4. After the run folder closes, it shows the figures and waits until their windows close.

``results_folder=None``, or the script option ``--no-save``, writes no file. ``show_figures=False``,
or ``--no-show``, shows no window. ``keep_figures=True`` keeps the figures open after the call for
interactive inspection.

The default run samples the 28 benchmarks of :data:`DEFAULT_BENCHMARK_KEYS`, the established
study list, with 1,000,000 rows for each benchmark with three or more variables. This is the full
study configuration. :data:`FAST_FIRST_RUN` holds a reduced configuration: four benchmarks that
cover one, two (with one and with two outputs), and three variables, and 20,000 rows for three
variables. Run it with ``run(**FAST_FIRST_RUN)`` or ``python visualize_benchmark_functions.py
--fast-first-run``::

    from examples.simple_examples.visualize_benchmark_functions import FAST_FIRST_RUN, run

    results = run(**FAST_FIRST_RUN, results_folder=None, show_figures=False)
    results[0].per_output[0].minimum

A reported minimum is the smallest sampled value, not a certificate of the continuous minimum.
The good share describes the samples only.

The plot helpers return unmanaged figures, which open no window. :func:`run` adds each figure to
the pyplot figure list, so that ``pyplot.show()`` can display it. Importing this module does not
import Matplotlib: :func:`run` and each plot helper import it when they start.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict

import numpy as np

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)
from designoptpy.core.choices import choice_key
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: The established study list of 28 catalogue benchmarks, in table and figure order. Five have
#: three or more variables (``Ackley-10-RegularLimits``, ``Colville``, ``ColvilleDixonPrice``,
#: ``DixonPrice-10``, ``Hartman3``), and three have two outputs (``ColvilleDixonPrice``,
#: ``GoldsteinPriceThreeHumpCamel``, ``TridZakharov``).
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = (
    "Ackley-10-RegularLimits",
    "Ackley-2",
    "Booth",
    "Bohachevsky3",
    "Branin",
    "Bukin6",
    "Colville",
    "ColvilleDixonPrice",
    "DixonPrice-2",
    "DixonPrice-10",
    "DropWave",
    "Eggholder",
    "GoldsteinPrice",
    "GoldsteinPriceThreeHumpCamel",
    "Griewank-2",
    "Hartman3",
    "HolderTable",
    "Levy13",
    "Matyas",
    "McCormick",
    "Rosenbrock-2",
    "RotatedHyperEllipsoid-2",
    "StyblinskiTang-2",
    "SumOfDifferentPowers-2",
    "ThreeHumpCamel",
    "Trid-2",
    "TridZakharov",
    "Zakharov-2",
)

#: Grid points of a one-variable benchmark.
DEFAULT_N_SAMPLES_1D: Final[int] = 100

#: Row budget of the two-variable grid. The default gives a 100 by 100 grid.
DEFAULT_N_SAMPLES_2D: Final[int] = 10_000

#: Uniform random rows of a benchmark with three or more variables.
DEFAULT_N_SAMPLES_HIGH_D: Final[int] = 1_000_000

#: Most rows evaluated in one call of a benchmark function.
DEFAULT_BATCH_SIZE: Final[int] = 10_000

#: Most retained rows of one benchmark, kept for the figures and the saved summaries.
DEFAULT_MAX_RETAINED_POINTS: Final[int] = 20_000

#: Sampling policy of a summary: a one-variable grid, a two-variable Cartesian grid, or
#: independent uniform rows for three or more variables.
type SamplingPolicy = Literal["complete-grid", "complete-cartesian-grid", "independent-uniform"]

# Figure formats that ``designoptpy.core.plotting.save_figure`` writes.
_FIGURE_FORMATS: Final[frozenset[str]] = frozenset(
    {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
)


class BenchmarkVisualizationSettings(TypedDict, total=False):
    """Name the sampling settings of :func:`run` that a fast first run replaces.

    Each key is a keyword of :func:`run`, with the same meaning and type. A typed dictionary
    declares the value type of each key, so ``run(**settings)`` passes type-checked keywords.
    """

    keys: Sequence[str]
    n_samples_1d: int
    n_samples_2d: int
    n_samples_high_d: int
    batch_size: int
    max_retained_points: int
    output_index: int


#: Reduced configuration of a fast first run: one benchmark with one variable
#: (``ForresterEtAl2008``), two with two variables and one or two outputs (``Booth``,
#: ``TridZakharov``), one with three variables (``Hartman3``), and 20,000 rows for three
#: variables instead of 1,000,000. Fewer rows give less precise statistics of ``Hartman3``.
FAST_FIRST_RUN: Final[BenchmarkVisualizationSettings] = {
    "keys": ("ForresterEtAl2008", "Booth", "TridZakharov", "Hartman3"),
    "n_samples_high_d": 20_000,
}


@dataclass(frozen=True, slots=True, eq=False)
class OutputStatistics(ImmutableArrayRecord):
    """Summary statistics of one benchmark output over every evaluated row.

    Attributes
    ----------
    mean : float
        Mean of the evaluated values.
    median : float or None
        Exact median of the evaluated values when every evaluated row is retained. None
        (unavailable) otherwise: an exact median needs every value at once, which the
        retained-row bound forbids, and the median of the retained rows is not the median of
        all evaluated values.
    std : float
        Population standard deviation (divisor ``n``) of the evaluated values.
    minimum, maximum : float
        Smallest and largest evaluated value. These are sampled extrema, not certificates of
        the continuous extrema.
    """

    mean: float
    median: float | None
    std: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True, eq=False)
class OutputProjection(ImmutableArrayRecord):
    """Name the displayed output of a benchmark and the coordinates that its views show.

    Attributes
    ----------
    output_index : int
        Zero-based index of the displayed output.
    name, unit : str
        Name and unit of that output. A benchmark without names gives ``Output k`` and the
        unit ``dimensionless``.
    lower_limit, upper_limit : float
        Inclusive requirement limits of that output. ``-inf`` or ``+inf`` marks an absent
        limit.
    coordinate_indices : tuple of int
        Zero-based design coordinates that the views show: the first ``min(3, d)`` ones.

    Notes
    -----
    The projection selects what a figure shows. It does not change the good and bad labels,
    which always use every output requirement.
    """

    output_index: int
    name: str
    unit: str
    lower_limit: float
    upper_limit: float
    coordinate_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkStatistics(ImmutableArrayRecord):
    """Bounded summary of one sampled benchmark: counts, statistics, and retained rows.

    Every evaluated row enters the counts and the per-output statistics. Only the retained
    rows, at most ``max_retained_points`` of them, are stored.

    Attributes
    ----------
    benchmark_key : str
        Key in the stored benchmark list, for example ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    number_samples_requested : int
        Requested row budget of the benchmark's variable count.
    number_evaluations : int
        Evaluated rows, the actual work. A two-variable grid can evaluate fewer rows than
        requested (see :func:`compute_benchmark_statistics`).
    grid_shape : tuple of int or None
        ``(n,)`` for one variable, ``(n1, n2)`` for two variables, None for uniform rows.
    sampling_policy : {"complete-grid", "complete-cartesian-grid", "independent-uniform"}
        How the rows were placed.
    number_good : int
        Evaluated rows whose every output lies within its inclusive limits.
    per_output : tuple of OutputStatistics
        One entry per output, over every evaluated row.
    retained_designs : ndarray of shape (r, n_dimensions)
        Retained designs, one per row, in evaluation order.
    retained_measures : ndarray of shape (r, n_outputs)
        Outputs of the retained designs.
    retained_is_good : ndarray of bool, shape (r,)
        Whether every output of a retained design lies within its limits.
    retained_row_indices : ndarray of int64, shape (r,)
        Zero-based positions of the retained rows in the evaluation order, strictly increasing.
    projection : OutputProjection
        The displayed output and coordinates of the views.

    Notes
    -----
    The properties :attr:`number_bad`, :attr:`percentage_good`, and :attr:`selected_values`
    derive from these fields.
    """

    benchmark_key: str
    display_name: str
    number_samples_requested: int
    number_evaluations: int
    grid_shape: tuple[int, ...] | None
    sampling_policy: SamplingPolicy
    number_good: int
    per_output: tuple[OutputStatistics, ...]
    retained_designs: FloatArray
    retained_measures: FloatArray
    retained_is_good: BoolArray
    retained_row_indices: IntArray
    projection: OutputProjection

    def __post_init__(self) -> None:
        """Check the retained arrays against the benchmark and store read-only copies.

        No explicit inputs. The method reads the benchmark from the registry, which sets the
        design width and the output count. Independent read-only arrays keep later edits of
        the source arrays from changing the summary.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the retained design width differs from the benchmark dimension, the measures
            are not ``(r, n_outputs)``, the labels are not one Boolean per retained row, the row
            indices are not strictly increasing integers in ``[0, number_evaluations)``, the
            statistics do not describe each output, or ``projection.output_index`` is not an
            output.
        KeyError
            If ``benchmark_key`` is not a registered benchmark.
        """
        entry = BENCHMARK_REGISTRY[self.benchmark_key]
        output_count = len(entry.output_names)
        designs = as_samples(self.retained_designs, name="retained_designs")
        measures = as_samples(self.retained_measures, name="retained_measures")
        labels = np.asarray(self.retained_is_good)
        indices = np.asarray(self.retained_row_indices)
        if designs.shape[1] != entry.design_space_lower_bound.shape[0]:
            raise ValueError("retained_designs dimensionality must match benchmark_key")
        if measures.shape != (designs.shape[0], output_count):
            raise ValueError(
                "retained_measures shape must match benchmark_key and retained_designs"
            )
        if labels.dtype != np.bool_ or labels.shape != (designs.shape[0],):
            raise ValueError("retained_is_good must contain one Boolean per retained row")
        if not np.issubdtype(indices.dtype, np.integer) or indices.shape != (designs.shape[0],):
            raise ValueError("retained_row_indices must contain one integer per retained row")
        if indices.size and (
            indices[0] < 0
            or indices[-1] >= self.number_evaluations
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError(
                "retained_row_indices must increase strictly within [0, number_evaluations)"
            )
        if len(self.per_output) != output_count:
            raise ValueError("per_output must describe each output column")
        if not 0 <= self.projection.output_index < output_count:
            raise ValueError("projection output_index must name an output of benchmark_key")
        object.__setattr__(self, "retained_designs", designs)
        object.__setattr__(self, "retained_measures", measures)
        object.__setattr__(self, "retained_is_good", labels)
        object.__setattr__(self, "retained_row_indices", indices.astype(np.int64))
        ImmutableArrayRecord.__post_init__(self)

    @property
    def number_bad(self) -> int:
        """Return the evaluated rows with at least one output outside its limits.

        Returns
        -------
        int
            ``number_evaluations - number_good``.
        """
        return self.number_evaluations - self.number_good

    @property
    def percentage_good(self) -> float:
        """Return the percentage of evaluated rows whose every output lies within its limits.

        Returns
        -------
        float
            ``100 * number_good / number_evaluations``, in ``[0, 100]``. It describes the
            samples only.
        """
        return 100.0 * self.number_good / self.number_evaluations

    @property
    def selected_values(self) -> FloatArray:
        """Return the retained values of the displayed output.

        Returns
        -------
        ndarray of shape (r,)
            ``retained_measures[:, projection.output_index]`` (a read-only view).
        """
        return self.retained_measures[:, self.projection.output_index]


def _grid_levels(lower: float, upper: float, count: int) -> FloatArray:
    """Return ``count`` evenly spaced levels on the closed interval ``[lower, upper]``.

    Parameters
    ----------
    lower, upper : float
        Finite interval bounds with ``lower <= upper``.
    count : int
        Number of levels. Two or more levels include both bounds. One level is the
        interval midpoint ``(lower + upper) / 2``.

    Returns
    -------
    ndarray of shape (count,)
        The levels in increasing order.

    Notes
    -----
    ``numpy.linspace`` with one level returns only the lower bound. The midpoint does not
    favor either bound.
    """
    if count == 1:
        return np.array([0.5 * (lower + upper)])
    return np.linspace(lower, upper, count)


def _sampling_plan(
    n_samples: int, dimension: int
) -> tuple[int, tuple[int, ...] | None, SamplingPolicy]:
    """Return the evaluated rows, the grid shape, and the policy of a row budget.

    Parameters
    ----------
    n_samples : int
        Positive row budget of the benchmark.
    dimension : int
        Positive number of design variables.

    Returns
    -------
    n_rows : int
        Evaluated rows, at most ``n_samples``.
    grid_shape : tuple of int or None
        ``(n_samples,)`` for one variable; ``(n1, n2)`` with ``n1 = floor(sqrt(n_samples))`` and
        ``n2 = floor(n_samples / n1)`` for two variables; None otherwise.
    policy : SamplingPolicy
        ``complete-grid``, ``complete-cartesian-grid``, or ``independent-uniform``.

    Notes
    -----
    ``n1 * n2`` never exceeds the budget, and the unused rows stay unused: a partial grid edge
    would make the grid incomplete. ``math.isqrt`` gives the exact integer square root.
    """
    if dimension == 1:
        return n_samples, (n_samples,), "complete-grid"
    if dimension == 2:
        first = math.isqrt(n_samples)
        second = n_samples // first
        return first * second, (first, second), "complete-cartesian-grid"
    return n_samples, None, "independent-uniform"


def _retained_positions(count: int, max_retained_points: int) -> IntArray:
    """Return the zero-based positions of the retained rows of an evaluation sequence.

    Parameters
    ----------
    count : int
        Positive number of evaluated rows.
    max_retained_points : int
        Positive bound of the retained rows.

    Returns
    -------
    ndarray of int64, shape (r,)
        ``r = min(count, max_retained_points)`` strictly increasing positions in
        ``[0, count)``. One position is the middle row ``count // 2``. Two or more positions
        are ``linspace(0, count - 1, r)`` rounded half up, so the first and the last row are
        retained.

    Notes
    -----
    Rounding half up, ``floor(x + 0.5)``, is used instead of NumPy's rounding half to even, so
    each position is the nearest row with ties to the later row. The step of the positions is
    at least one, so no position repeats.
    """
    retained = min(count, max_retained_points)
    if retained == 1:
        return np.array([count // 2], dtype=np.int64)
    return np.floor(np.linspace(0, count - 1, retained) + 0.5).astype(np.int64)


def _check_counts(
    *,
    n_samples_1d: int,
    n_samples_2d: int,
    n_samples_high_d: int,
    batch_size: int,
    max_retained_points: int,
    output_index: int,
) -> tuple[int, int, int, int, int, int]:
    """Check the five positive counts and the nonnegative output index of a request.

    Parameters
    ----------
    n_samples_1d, n_samples_2d, n_samples_high_d, batch_size, max_retained_points : int
        Positive integers: Python or NumPy integers.
    output_index : int
        Nonnegative integer: a Python or NumPy integer.

    Returns
    -------
    tuple of int
        ``(n_samples_1d, n_samples_2d, n_samples_high_d, batch_size, max_retained_points,
        output_index)`` as built-in integers. A NumPy integer becomes an ``int``, so the
        summary records and ``benchmark_summaries.json`` hold plain integers, which the
        ``json`` module can write.

    Raises
    ------
    TypeError
        If a value is not an integer or is a Boolean.
    ValueError
        If a count is below one or ``output_index`` is negative.
    """
    return (
        validate_integer(n_samples_1d, "n_samples_1d", minimum=1),
        validate_integer(n_samples_2d, "n_samples_2d", minimum=1),
        validate_integer(n_samples_high_d, "n_samples_high_d", minimum=1),
        validate_integer(batch_size, "batch_size", minimum=1),
        validate_integer(max_retained_points, "max_retained_points", minimum=1),
        validate_integer(output_index, "output_index", minimum=0),
    )


def _check_output_index(entry: BenchmarkDefinition, key: str, output_index: int) -> None:
    """Check that an output index names an output of one benchmark.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Registry entry of the benchmark.
    key : str
        Its key, named in the error message.
    output_index : int
        Nonnegative zero-based output index.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If ``output_index`` is at least the output count of the benchmark.
    """
    if output_index >= len(entry.output_names):
        raise ValueError(
            f"output_index {output_index} exceeds the outputs of benchmark {key!r} "
            f"({len(entry.output_names)} outputs)"
        )


def compute_benchmark_statistics(
    key: str,
    *,
    n_samples_1d: int = DEFAULT_N_SAMPLES_1D,
    n_samples_2d: int = DEFAULT_N_SAMPLES_2D,
    n_samples_high_d: int = DEFAULT_N_SAMPLES_HIGH_D,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_retained_points: int = DEFAULT_MAX_RETAINED_POINTS,
    output_index: int = 0,
    rng: np.random.Generator | int | None = None,
) -> BenchmarkStatistics:
    """Sample one benchmark in batches and return its bounded summary.

    The function builds the rows of the sampling plan (module docstring), evaluates them in
    batches of at most ``batch_size`` rows, and updates the extrema, the moments, and the good
    count of each batch. It copies the rows at the retained positions into the record. A row is
    good when every output lies within its inclusive limits (``lower <= y <= upper``).

    Parameters
    ----------
    key : str
        Key into :data:`designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    n_samples_1d : int, default=DEFAULT_N_SAMPLES_1D
        Positive grid size of a one-variable benchmark. One sample is the domain midpoint.
    n_samples_2d : int, default=DEFAULT_N_SAMPLES_2D
        Positive row budget of a two-variable benchmark. The grid has ``floor(sqrt(B))``
        levels of coordinate 1 and ``floor(B / floor(sqrt(B)))`` levels of coordinate 2, so it
        can evaluate fewer rows than the budget (7 gives 2 by 3). A budget ``k * k`` gives the
        square grid of ``k`` levels per axis. Surface views need two levels per axis.
    n_samples_high_d : int, default=DEFAULT_N_SAMPLES_HIGH_D
        Positive number of uniform random rows of a benchmark with three or more variables.
    batch_size : int, default=DEFAULT_BATCH_SIZE
        Positive number of rows in one call of the benchmark function. It changes no count,
        extremum, retained row, or label; the mean and the standard deviation can differ in the
        last digits.
    max_retained_points : int, default=DEFAULT_MAX_RETAINED_POINTS
        Positive bound of the retained rows.
    output_index : int, default=0
        Zero-based index of the displayed output, recorded in ``projection``.
    rng : numpy.random.Generator | int | None
        Generator of the uniform rows: a Generator, an integer seed, or None for a fresh
        generator. ``numpy.random.default_rng`` converts it once. Only three or more variables
        draw from it.

    Returns
    -------
    BenchmarkStatistics
        The counts, the per-output statistics over every evaluated row, the retained rows, and
        the projection of the displayed output.

    Raises
    ------
    KeyError
        If ``key`` is not a registered benchmark.
    TypeError
        If a count or ``output_index`` is not an integer, or is a Boolean.
    ValueError
        If a count is below one, ``output_index`` is negative or not an output of the
        benchmark, or a batch returns the wrong output shape or a value that is not finite.
        Every input check runs before the first evaluation.

    Notes
    -----
    Numerical domain: finite design bounds; outputs must be finite float64 values. Memory holds
    one batch of ``batch_size * d`` designs plus ``r * (d + m)`` retained values for ``m``
    outputs.

    The mean and the population standard deviation (divisor ``n``) merge per-batch moments
    exactly with the parallel update of Chan, Golub, and LeVeque. For the running count, mean,
    and sum of squared deviations ``(n_a, mean_a, M2_a)`` and a batch ``(n_b, mean_b, M2_b)``:
    ``delta = mean_b - mean_a``, ``n = n_a + n_b``, ``mean = mean_a + delta * n_b / n``, and
    ``M2 = M2_a + M2_b + delta**2 * n_a * n_b / n``; then ``std = sqrt(M2 / n)``. The merge is
    exact in real arithmetic; in float64 it can differ from a one-batch result in the last
    digits.

    The grid rows of two variables are in NumPy C order: coordinate 1 changes slowest, so
    ``retained_designs[:, 0].reshape(n1, n2)`` is constant along each row when every row is
    retained. Uniform rows draw all coordinates of a row together, in batch order, so the batch
    boundaries do not change the sequence. The reported minimum is a sampled minimum, not a
    certificate of the continuous minimum; the good share describes the samples only.
    """
    entry = BENCHMARK_REGISTRY[key]
    # Built-in integers from here on, so the record holds no NumPy integer.
    (
        n_samples_1d,
        n_samples_2d,
        n_samples_high_d,
        batch_size,
        max_retained_points,
        output_index,
    ) = _check_counts(
        n_samples_1d=n_samples_1d,
        n_samples_2d=n_samples_2d,
        n_samples_high_d=n_samples_high_d,
        batch_size=batch_size,
        max_retained_points=max_retained_points,
        output_index=output_index,
    )
    _check_output_index(entry, key, output_index)
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    dimension = lower.shape[0]
    output_count = len(entry.output_names)
    lower_limits = np.broadcast_to(entry.desired_output_lower_limit, (output_count,))
    upper_limits = np.broadcast_to(entry.desired_output_upper_limit, (output_count,))
    requested = {1: n_samples_1d, 2: n_samples_2d}.get(dimension, n_samples_high_d)
    n_rows, grid_shape, policy = _sampling_plan(requested, dimension)
    generator = np.random.default_rng(rng)
    # Grid levels of one or two variables; uniform rows need none.
    levels: tuple[FloatArray, ...] = ()
    if grid_shape is not None:
        levels = tuple(
            _grid_levels(lower[axis], upper[axis], size) for axis, size in enumerate(grid_shape)
        )

    positions = _retained_positions(n_rows, max_retained_points)
    retained_designs = np.empty((positions.size, dimension))
    retained_measures = np.empty((positions.size, output_count))
    retained_is_good = np.empty(positions.size, dtype=np.bool_)
    minimum = np.full(output_count, np.inf)
    maximum = np.full(output_count, -np.inf)
    count = 0
    mean = np.zeros(output_count)
    squared_deviations = np.zeros(output_count)
    number_good = 0
    for start in range(0, n_rows, batch_size):
        stop = min(start + batch_size, n_rows)
        # Build the rows of this batch directly from the plan.
        if dimension == 1:
            designs = levels[0][start:stop, np.newaxis]
        elif dimension == 2:
            # Row k is (levels1[k // n2], levels2[k % n2]): coordinate 1 changes slowest.
            row = np.arange(start, stop)
            second_count = levels[1].size
            designs = np.column_stack(
                (levels[0][row // second_count], levels[1][row % second_count])
            )
        else:
            designs = generator.uniform(lower, upper, size=(stop - start, dimension))
        outputs = as_float_array(entry.function(designs), name="benchmark output")
        if outputs.ndim == 1:
            outputs = outputs[:, np.newaxis]
        if outputs.shape != (stop - start, output_count):
            raise ValueError("benchmark output must have one declared output row per design")
        if not np.all(np.isfinite(outputs)):
            raise ValueError("benchmark output must contain finite values in every evaluated row")
        is_good = np.all((outputs >= lower_limits) & (outputs <= upper_limits), axis=1)

        # Every evaluated row enters the extrema, the good count, and the moments.
        minimum = np.minimum(minimum, outputs.min(axis=0))
        maximum = np.maximum(maximum, outputs.max(axis=0))
        number_good += int(np.count_nonzero(is_good))
        batch_count = stop - start
        batch_mean = outputs.mean(axis=0)
        batch_squared = np.sum((outputs - batch_mean) ** 2, axis=0)
        total = count + batch_count
        delta = batch_mean - mean
        mean = mean + delta * (batch_count / total)
        squared_deviations = (
            squared_deviations + batch_squared + delta**2 * (count * batch_count / total)
        )
        count = total

        # Copy the retained rows of this batch into the preallocated arrays.
        first, last = np.searchsorted(positions, (start, stop))
        local = positions[first:last] - start
        retained_designs[first:last] = designs[local]
        retained_measures[first:last] = outputs[local]
        retained_is_good[first:last] = is_good[local]

    every_row_retained = positions.size == n_rows
    per_output = tuple(
        OutputStatistics(
            mean=float(mean[column]),
            median=(float(np.median(retained_measures[:, column])) if every_row_retained else None),
            std=math.sqrt(float(squared_deviations[column]) / n_rows),
            minimum=float(minimum[column]),
            maximum=float(maximum[column]),
        )
        for column in range(output_count)
    )
    projection = OutputProjection(
        output_index=output_index,
        name=entry.output_names[output_index],
        unit=entry.output_units[output_index],
        lower_limit=float(lower_limits[output_index]),
        upper_limit=float(upper_limits[output_index]),
        coordinate_indices=tuple(range(min(3, dimension))),
    )
    return BenchmarkStatistics(
        benchmark_key=key,
        display_name=entry.display_name,
        number_samples_requested=requested,
        number_evaluations=n_rows,
        grid_shape=grid_shape,
        sampling_policy=policy,
        number_good=number_good,
        per_output=per_output,
        retained_designs=retained_designs,
        retained_measures=retained_measures,
        retained_is_good=retained_is_good,
        retained_row_indices=positions,
        projection=projection,
    )


def _table_labels(entry: BenchmarkDefinition) -> tuple[str, ...]:
    """Return the table row labels of one benchmark, one per output.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Registry entry of the benchmark.

    Returns
    -------
    tuple of str
        ``(display_name,)`` for one output; ``f"{display_name} [{output_name}]"`` for each
        output otherwise.
    """
    if len(entry.output_names) == 1:
        return (entry.display_name,)
    return tuple(f"{entry.display_name} [{name}]" for name in entry.output_names)


def print_benchmark_statistics_table(
    keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    *,
    n_samples_1d: int = DEFAULT_N_SAMPLES_1D,
    n_samples_2d: int = DEFAULT_N_SAMPLES_2D,
    n_samples_high_d: int = DEFAULT_N_SAMPLES_HIGH_D,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_retained_points: int = DEFAULT_MAX_RETAINED_POINTS,
    output_index: int = 0,
    rng: np.random.Generator | int | None = 13,
) -> tuple[BenchmarkStatistics, ...]:
    """Sample each benchmark and print its statistics rows as soon as it is evaluated.

    The function checks every key and the output index for every benchmark first. Then it
    prints the header, evaluates the benchmarks in the given order, and prints the rows of each
    benchmark when it finishes. A benchmark with several outputs prints one row per output.

    Parameters
    ----------
    keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to summarize, in table order.
    n_samples_1d, n_samples_2d, n_samples_high_d, batch_size, max_retained_points : int
        Sampling settings of :func:`compute_benchmark_statistics`, with its defaults.
    output_index : int, default=0
        Zero-based displayed output; it must be an output of every selected benchmark.
    rng : numpy.random.Generator | int | None, default=13
        Generator of the uniform rows: a Generator, an integer seed, or None for a fresh
        generator. ``numpy.random.default_rng`` converts it once, and every benchmark draws
        from that one generator in selection order.

    Returns
    -------
    tuple of BenchmarkStatistics
        One entry per requested benchmark, in the given order.

    Raises
    ------
    KeyError
        If a key is not a registered benchmark.
    TypeError, ValueError
        As in :func:`compute_benchmark_statistics`. Every input check runs before the header
        is printed and before the first evaluation.

    Notes
    -----
    The columns are the variable count ``d``, the evaluated rows, the mean, the median
    (``n/a`` when unavailable), the population standard deviation, the sampled minimum and
    maximum, and ``Good(%)``, the percentage of evaluated rows whose every output lies within
    its limits. ``Good(%)`` is the same on every row of a benchmark, because it uses every
    output. The label width comes from the registry, so it is known before the first evaluation.
    """
    entries = tuple(BENCHMARK_REGISTRY[key] for key in keys)
    _check_counts(
        n_samples_1d=n_samples_1d,
        n_samples_2d=n_samples_2d,
        n_samples_high_d=n_samples_high_d,
        batch_size=batch_size,
        max_retained_points=max_retained_points,
        output_index=output_index,
    )
    for key, entry in zip(keys, entries, strict=True):
        _check_output_index(entry, key, output_index)
    width = max(
        [len("Benchmark")] + [len(label) for entry in entries for label in _table_labels(entry)]
    )
    header = (
        f"{'Benchmark':<{width}} {'d':>4} {'Evaluations':>12} {'Mean':>12} {'Median':>12} "
        f"{'Std':>12} {'Minimum':>12} {'Maximum':>12} {'Good(%)':>8}"
    )
    print("=" * len(header), flush=True)
    print(header, flush=True)
    print("-" * len(header), flush=True)
    generator = np.random.default_rng(rng)
    results: list[BenchmarkStatistics] = []
    for key, entry in zip(keys, entries, strict=True):
        result = compute_benchmark_statistics(
            key,
            n_samples_1d=n_samples_1d,
            n_samples_2d=n_samples_2d,
            n_samples_high_d=n_samples_high_d,
            batch_size=batch_size,
            max_retained_points=max_retained_points,
            output_index=output_index,
            rng=generator,
        )
        dimension = entry.design_space_lower_bound.shape[0]
        for label, stats in zip(_table_labels(entry), result.per_output, strict=True):
            median_text = "n/a" if stats.median is None else f"{stats.median:.4g}"
            print(
                f"{label:<{width}} {dimension:>4d} {result.number_evaluations:>12d} "
                f"{stats.mean:>12.4g} {median_text:>12} {stats.std:>12.4g} "
                f"{stats.minimum:>12.4g} {stats.maximum:>12.4g} {result.percentage_good:>8.2f}",
                flush=True,
            )
        results.append(result)
    print("=" * len(header), flush=True)
    return tuple(results)


def _plot_entry(statistics: BenchmarkStatistics, dimensions: int) -> BenchmarkDefinition:
    """Resolve the benchmark record and check the coordinate count that a view shows.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Summary of one benchmark.
    dimensions : int
        Coordinates of the view: 1 (curve), 2 (surface and projection), or 3 (3-D view, which
        shows the first three coordinates of three or more variables).

    Returns
    -------
    BenchmarkDefinition
        Matching benchmark bounds, response limits, and display name.

    Raises
    ------
    ValueError
        If ``min(d, 3)`` of the retained designs differs from ``dimensions``.
    KeyError
        If the benchmark key is unavailable.

    Notes
    -----
    A curve or a surface associates design coordinates with one response. The check keeps a
    view from interpreting another design width as its geometry.
    """
    entry = BENCHMARK_REGISTRY[statistics.benchmark_key]
    if min(statistics.retained_designs.shape[1], 3) != dimensions:
        raise ValueError("statistics dimensionality does not match this plot")
    return entry


def _response_label(projection: OutputProjection) -> str:
    """Return the axis label of the displayed output.

    Parameters
    ----------
    projection : OutputProjection
        The displayed output.

    Returns
    -------
    str
        The output name for the unit ``dimensionless``, else ``f"{name} [{unit}]"``.
    """
    if projection.unit == "dimensionless":
        return projection.name
    return f"{projection.name} [{projection.unit}]"


def _view_title(statistics: BenchmarkStatistics) -> str:
    """Return the title of a curve or a surface view.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Summary of one benchmark.

    Returns
    -------
    str
        The display name for one output; ``f"{display_name}: {output name}"`` for more outputs.
    """
    if len(statistics.per_output) == 1:
        return statistics.display_name
    return f"{statistics.display_name}: {statistics.projection.name}"


def _has_complete_grid(statistics: BenchmarkStatistics) -> bool:
    """Return whether the retained rows form a complete grid with two levels per axis.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Summary of a two-variable benchmark.

    Returns
    -------
    bool
        True when every evaluated row is retained and ``grid_shape == (n1, n2)`` with
        ``n1 >= 2`` and ``n2 >= 2``.
    """
    shape = statistics.grid_shape
    return (
        statistics.retained_designs.shape[0] == statistics.number_evaluations
        and shape is not None
        and len(shape) == 2
        and min(shape) >= 2
    )


def plot_benchmark_1d(statistics: BenchmarkStatistics, *, figure: Figure | None = None) -> Figure:
    """Plot the displayed output of a one-variable benchmark over its retained designs.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark with one design
        variable. ``statistics.projection`` selects the output.
    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with the curve and the finite limits of the
        displayed output drawn as horizontal reference lines.

    Raises
    ------
    ValueError
        If the statistics do not have one design variable.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    The curve joins the retained responses. It adds no evaluation between them. With the
    default bounds every grid point is retained, so the curve joins every evaluated point.
    """
    entry = _plot_entry(statistics, 1)
    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    from designoptpy.core.plotting.style import figure_size

    projection = statistics.projection
    figure = Figure(figsize=figure_size("landscape")) if figure is None else figure
    axes = figure.add_subplot(1, 1, 1)
    axes.plot(statistics.retained_designs[:, 0], statistics.selected_values, "b-", linewidth=1.5)
    if np.isfinite(projection.lower_limit):
        axes.axhline(
            projection.lower_limit,
            color="m",
            linestyle="--",
            linewidth=1.5,
            label="Desired lower limit",
        )
    if np.isfinite(projection.upper_limit):
        axes.axhline(
            projection.upper_limit,
            color="c",
            linestyle="--",
            linewidth=1.5,
            label="Desired upper limit",
        )
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_xlabel("x")
    axes.set_ylabel(_response_label(projection))
    axes.set_title(_view_title(statistics))
    axes.grid(True, alpha=0.25)
    if np.isfinite(projection.lower_limit) or np.isfinite(projection.upper_limit):
        axes.legend(loc="best")
    return figure


def plot_benchmark_2d_surface(
    statistics: BenchmarkStatistics, *, figure: Figure | None = None
) -> Figure:
    """Plot the displayed output of a two-variable benchmark as a surface with limit planes.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark with two design
        variables. Every evaluated row must be retained, and ``grid_shape`` must be
        ``(n1, n2)`` with two or more levels per axis. ``statistics.projection`` selects the
        output.
    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with a new three-dimensional surface axes.
        Translucent planes show the finite limits of the displayed output.

    Raises
    ------
    ValueError
        If the statistics do not have two design variables, or if the retained rows do not
        form a complete structured grid with two or more distinct levels per axis. The message
        names the surface.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    The rows are in NumPy C order (coordinate 1 changes slowest), so a ``(n1, n2)`` reshape
    gives the grid. The surface connects the sampled heights over the grid cells. The planes
    show the response levels that separate accepted and rejected values of this output only;
    the other outputs can still make a design bad.
    """
    entry = _plot_entry(statistics, 2)
    if not _has_complete_grid(statistics):
        raise ValueError(
            "surface requires every evaluated row of a grid with two or more levels per axis"
        )
    assert statistics.grid_shape is not None
    shape = statistics.grid_shape
    x1_grid = statistics.retained_designs[:, 0].reshape(shape)
    x2_grid = statistics.retained_designs[:, 1].reshape(shape)
    output_grid = statistics.selected_values.reshape(shape)
    if not np.all(x1_grid == x1_grid[:, :1]) or not np.all(x2_grid == x2_grid[:1, :]):
        raise ValueError("surface requires a structured grid")
    if len(np.unique(x1_grid)) != shape[0] or len(np.unique(x2_grid)) != shape[1]:
        raise ValueError("surface requires distinct levels per axis")
    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    from designoptpy.core.plotting.style import figure_size

    projection = statistics.projection
    figure = Figure(figsize=figure_size("square")) if figure is None else figure
    axes = figure.add_subplot(1, 1, 1, projection="3d")
    # At most five ticks per axis keep the tick labels of the square view apart.
    axes.locator_params(nbins=4)
    axes.plot_surface(x1_grid, x2_grid, output_grid, cmap="viridis", edgecolor="none")
    # A limit plane is flat, so its four corners define it: one polygon instead of one per
    # grid cell. Its extent is the extent of the sampled grid.
    plane_x1, plane_x2 = np.meshgrid(
        [x1_grid.min(), x1_grid.max()], [x2_grid.min(), x2_grid.max()], indexing="ij"
    )
    for limit, color in ((projection.lower_limit, "m"), (projection.upper_limit, "c")):
        if np.isfinite(limit):
            axes.plot_surface(plane_x1, plane_x2, np.full((2, 2), limit), color=color, alpha=0.25)
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_ylim(entry.design_space_lower_bound[1], entry.design_space_upper_bound[1])
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_zlabel(_response_label(projection))
    axes.set_title(_view_title(statistics))
    axes.view_init(30, 45)
    return figure


def plot_benchmark_2d_projection(
    statistics: BenchmarkStatistics,
    *,
    figure: Figure | None = None,
    max_points: int = 2000,
    rng: np.random.Generator | int | None = None,
) -> Figure:
    """Plot the good and bad retained designs of a two-variable benchmark.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark with two design
        variables and any number of outputs.
    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.
    max_points : int, default=2000
        Maximum number of points shown; a random subset of the retained rows is drawn when
        there are more.
    rng : numpy.random.Generator | int | None
        Generator of the point subset: a Generator, an integer seed, or None for a fresh
        generator. ``numpy.random.default_rng`` converts it.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with a new scatter axes of the good and the bad
        retained designs.

    Raises
    ------
    ValueError
        If the statistics do not have two design variables.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    Each displayed design keeps its evaluated label, which uses every output requirement. The
    random subset bounds the displayed data without changing the statistics. A scatter plot
    shows sampled evidence and cannot certify unsampled parts of the domain.
    """
    entry = _plot_entry(statistics, 2)
    n_samples = statistics.retained_designs.shape[0]
    if n_samples > max_points:
        generator = np.random.default_rng(rng)
        indices = generator.choice(n_samples, size=max_points, replace=False)
    else:
        indices = np.arange(n_samples)
    samples = statistics.retained_designs[indices]
    within = statistics.retained_is_good[indices]

    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    from designoptpy.core.plotting.style import figure_size

    # The constrained layout keeps the axis labels inside the saved square.
    figure = (
        Figure(figsize=figure_size("square"), layout="constrained") if figure is None else figure
    )
    axes = figure.add_subplot(1, 1, 1)
    axes.scatter(
        samples[within, 0], samples[within, 1], s=15, c="tab:green", label="Within desired limits"
    )
    axes.scatter(
        samples[~within, 0], samples[~within, 1], s=15, c="tab:red", label="Outside desired limits"
    )
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_ylim(entry.design_space_lower_bound[1], entry.design_space_upper_bound[1])
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    # Two lines keep a long benchmark name inside the square figure.
    axes.set_title(f"{statistics.display_name}\nDesign Classification")
    axes.grid(True, alpha=0.25)
    axes.legend(loc="best")
    return figure


def plot_benchmark_3d_projection(
    statistics: BenchmarkStatistics, *, figure: Figure | None = None
) -> Figure:
    """Plot the retained designs of a benchmark with three or more variables in three 3-D panels.

    Panel 1 colors every retained design by the displayed output. Panel 2 shows the good
    retained designs and panel 3 the bad ones, so one class cannot hide the other. Each panel
    shows the first three design coordinates.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark with three or more
        design variables. ``statistics.projection`` selects the output.
    figure : matplotlib.figure.Figure, optional
        Add the three panels to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged 15 by 5 inch figure without opening a window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with three new 3-D axes in one row and a figure
        title ``"<display name>: <response label>, requirement [<lower>, <upper>]"``. The
        scatter collections carry the ``gid`` values ``"selected-response"``,
        ``"good-designs"``, and ``"bad-designs"``.

    Raises
    ------
    ValueError
        If the statistics have fewer than three design variables.

    Notes
    -----
    The caller owns the returned figure. With an unmanaged figure, call ``figure.clear()``
    after use to release rendering data.

    The good and bad classes use every output requirement, so in a multi-output benchmark a
    design can be bad although the displayed output meets its limits. Good designs are green
    circles and bad designs red crosses: the marker shape is a second cue besides the color.
    The axis limits of every panel are the design bounds of the first three coordinates, so the
    panels compare directly. More than three variables are shown by their first three
    coordinates only; the other coordinates vary within each displayed point cloud.
    """
    entry = _plot_entry(statistics, 3)
    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR

    projection = statistics.projection
    designs = statistics.retained_designs[:, :3]
    good = statistics.retained_is_good
    n_retained = designs.shape[0]
    response_label = _response_label(projection)
    figure = Figure(figsize=(15.0, 5.0)) if figure is None else figure
    figure.suptitle(
        f"{statistics.display_name}: {response_label}, requirement "
        f"[{projection.lower_limit:g}, {projection.upper_limit:g}]"
    )
    panels = [figure.add_subplot(1, 3, index, projection="3d") for index in (1, 2, 3)]
    response = panels[0].scatter(
        designs[:, 0],
        designs[:, 1],
        designs[:, 2],
        c=statistics.selected_values,
        cmap="viridis",
        s=6,
        gid="selected-response",
    )
    figure.colorbar(response, ax=panels[0], label=response_label, shrink=0.7, pad=0.15)
    panels[0].set_title("Selected response")
    panels[1].scatter(
        designs[good, 0],
        designs[good, 1],
        designs[good, 2],
        color=GOOD_COLOR,
        marker="o",
        s=3,
        gid="good-designs",
    )
    panels[1].set_title(f"Good designs ({int(np.count_nonzero(good))} of {n_retained} retained)")
    panels[2].scatter(
        designs[~good, 0],
        designs[~good, 1],
        designs[~good, 2],
        color=BAD_COLOR,
        marker="x",
        s=3,
        gid="bad-designs",
    )
    panels[2].set_title(f"Bad designs ({int(np.count_nonzero(~good))} of {n_retained} retained)")
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    for axes in panels:
        axes.set_xlim(lower[0], upper[0])
        axes.set_ylim(lower[1], upper[1])
        axes.set_zlim(lower[2], upper[2])
        axes.set_xlabel("$x_{1}$")
        axes.set_ylabel("$x_{2}$")
        axes.set_zlabel("$x_{3}$")
    return figure


def plot_benchmark(
    key: str,
    *,
    statistics: BenchmarkStatistics | None = None,
    rng: np.random.Generator | int | None = None,
) -> dict[str, Figure]:
    """Return every view that the benchmark's design dimension supports, by view name.

    One variable gives ``{"curve"}``. Two variables give ``{"surface", "projection"}`` when the
    retained rows form a complete grid with two levels per axis, else ``{"projection"}``. Three
    or more variables give ``{"projection-3d"}``. Benchmarks with any number of outputs are
    allowed; ``statistics.projection`` selects the displayed output.

    Parameters
    ----------
    key : str
        Key in the stored benchmark list to plot.
    statistics : BenchmarkStatistics, optional
        Precomputed statistics with the same benchmark key; computed with default settings
        when omitted. A mismatch fails before figure creation.
    rng : numpy.random.Generator | int | None
        Generator of the statistics computation and of the projection subset: a Generator, an
        integer seed, or None for a fresh generator. ``numpy.random.default_rng`` converts it
        once, so the two steps draw from one generator in sequence.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        The views in drawing order, keyed by ``"curve"``, ``"surface"``, ``"projection"``, or
        ``"projection-3d"``.

    Raises
    ------
    KeyError
        If ``key`` is not a registered benchmark.
    ValueError
        If ``statistics`` belongs to another benchmark.

    Notes
    -----
    Returned figures are unmanaged and open no windows. Clear them after saving or embedding
    them in a graphical application. For an interactive window, pass ``pyplot.figure()`` to
    a concrete plot helper such as :func:`plot_benchmark_1d`.
    """
    entry = BENCHMARK_REGISTRY[key]
    dimensions = entry.design_space_lower_bound.shape[0]
    generator = np.random.default_rng(rng)
    resolved = (
        compute_benchmark_statistics(key, rng=generator) if statistics is None else statistics
    )
    if resolved.benchmark_key != key:
        raise ValueError("statistics benchmark_key must match key")
    if dimensions == 1:
        return {"curve": plot_benchmark_1d(resolved)}
    if dimensions == 2:
        views: dict[str, Figure] = {}
        if _has_complete_grid(resolved):
            views["surface"] = plot_benchmark_2d_surface(resolved)
        views["projection"] = plot_benchmark_2d_projection(resolved, rng=generator)
        return views
    return {"projection-3d": plot_benchmark_3d_projection(resolved)}


def _json_number(value: float) -> float | str:
    """Return a float as a strict JSON value: the number, or ``"inf"`` or ``"-inf"``.

    Parameters
    ----------
    value : float
        A finite or infinite float.

    Returns
    -------
    float or str
        ``value`` when finite; ``"inf"`` or ``"-inf"`` for an infinite value. ``float()``
        reads both strings back.

    Raises
    ------
    ValueError
        If ``value`` is NaN, which a summary never holds.
    """
    if math.isnan(value):
        raise ValueError("a benchmark summary value is NaN")
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _summary_document(statistics: BenchmarkStatistics) -> dict[str, object]:
    """Return the JSON object of one benchmark summary.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Summary of one benchmark.

    Returns
    -------
    dict
        The counts, the policy, one object per output with its limits and statistics (median
        ``None`` when unavailable), the projection, the retained row count, and the name of the
        retained-row file ``<key>_retained.npz``.
    """
    entry = BENCHMARK_REGISTRY[statistics.benchmark_key]
    output_count = len(entry.output_names)
    lower = np.broadcast_to(entry.desired_output_lower_limit, (output_count,))
    upper = np.broadcast_to(entry.desired_output_upper_limit, (output_count,))
    return {
        "benchmark_key": statistics.benchmark_key,
        "display_name": statistics.display_name,
        "dimension": int(entry.design_space_lower_bound.shape[0]),
        "number_samples_requested": statistics.number_samples_requested,
        "number_evaluations": statistics.number_evaluations,
        "grid_shape": None if statistics.grid_shape is None else list(statistics.grid_shape),
        "sampling_policy": statistics.sampling_policy,
        "number_good": statistics.number_good,
        "number_bad": statistics.number_bad,
        "percentage_good": statistics.percentage_good,
        "outputs": [
            {
                "name": entry.output_names[index],
                "unit": entry.output_units[index],
                "lower_limit": _json_number(float(lower[index])),
                "upper_limit": _json_number(float(upper[index])),
                "mean": stats.mean,
                "median": stats.median,
                "std": stats.std,
                "minimum": stats.minimum,
                "maximum": stats.maximum,
            }
            for index, stats in enumerate(statistics.per_output)
        ],
        "projection": {
            "output_index": statistics.projection.output_index,
            "coordinate_indices": list(statistics.projection.coordinate_indices),
        },
        "retained_rows": int(statistics.retained_designs.shape[0]),
        "retained_file": f"{statistics.benchmark_key}_retained.npz",
    }


def _save_summaries(
    folder: Path,
    results: Sequence[BenchmarkStatistics],
    options: Mapping[str, object],
) -> None:
    """Write ``benchmark_summaries.json`` and one ``<key>_retained.npz`` file per benchmark.

    Parameters
    ----------
    folder : pathlib.Path
        Existing run folder.
    results : sequence of BenchmarkStatistics
        Summaries in table order.
    options : mapping
        The sampling and figure options of the run, as JSON values.

    Returns
    -------
    None
        No return value. The JSON file is strict JSON (no NaN); an infinite limit is the
        string ``"inf"`` or ``"-inf"``, and an unavailable median is ``null``.
    """
    for statistics in results:
        np.savez_compressed(
            folder / f"{statistics.benchmark_key}_retained.npz",
            retained_designs=statistics.retained_designs,
            retained_measures=statistics.retained_measures,
            retained_is_good=statistics.retained_is_good,
            retained_row_indices=statistics.retained_row_indices,
        )
    document = {
        "options": dict(options),
        "benchmarks": [_summary_document(statistics) for statistics in results],
    }
    (folder / "benchmark_summaries.json").write_text(
        json.dumps(document, allow_nan=False, indent=2), encoding="utf-8"
    )


def run(
    *,
    keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    n_samples_1d: int = DEFAULT_N_SAMPLES_1D,
    n_samples_2d: int = DEFAULT_N_SAMPLES_2D,
    n_samples_high_d: int = DEFAULT_N_SAMPLES_HIGH_D,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_retained_points: int = DEFAULT_MAX_RETAINED_POINTS,
    output_index: int = 0,
    rng: np.random.Generator | int | None = 13,
    create_figures: bool = True,
    figure_formats: Sequence[str] = ("png",),
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[BenchmarkStatistics, ...]:
    """Print the statistics table, then draw, save, and show the views of each benchmark.

    The function checks every input, opens the run folder, prints the table of
    :func:`print_benchmark_statistics_table` (each row appears when its benchmark is
    evaluated), draws the views of :func:`plot_benchmark`, saves the figures and the summaries,
    closes the run folder, and then shows the figures. The defaults are the full study
    configuration; :data:`FAST_FIRST_RUN` holds a reduced one.

    Parameters
    ----------
    keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list, in table and figure order.
    n_samples_1d, n_samples_2d, n_samples_high_d, batch_size, max_retained_points : int
        Positive sampling settings of :func:`compute_benchmark_statistics`, with its defaults.
    output_index : int, default=0
        Zero-based displayed output; it must be an output of every selected benchmark. The
        good and bad labels use every output.
    rng : numpy.random.Generator | int | None, default=13
        Generator of the uniform rows and of the subset of points in each projection: a
        Generator, an integer seed, or None for a fresh generator. ``numpy.random.default_rng``
        converts it once. The table draws from it first, so the figures do not change the table
        values.
    create_figures : bool, default=True
        Draw the views. False draws no figure; the table and the summaries stay.
    figure_formats : sequence of str, default=("png",)
        Nonempty formats of each saved figure, any of ``png``, ``pdf``, ``svg``, ``eps``,
        ``jpg``, ``jpeg``, ``tif``, and ``tiff`` (choice-name rule of
        :mod:`designoptpy.core.choices`).
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/visualize_benchmark_functions/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call; one file per view and
        format, ``<key>_<view>.<format>`` with the views ``curve``, ``surface``,
        ``projection``, and ``projection-3d``; ``benchmark_summaries.json`` with the options and
        every summary; and ``<key>_retained.npz`` with the retained rows of each benchmark.
        None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting, so the caller can interact with them. Without
        ``show_figures``, nothing is displayed until the caller calls ``pyplot.show()``.
        With ``results_folder=None`` and both options False, the call draws no figure.

    Returns
    -------
    tuple of BenchmarkStatistics
        One entry per requested benchmark, in the given order.

    Raises
    ------
    KeyError
        If a key is not a registered benchmark.
    TypeError
        If a count or ``output_index`` is not an integer, or ``create_figures``,
        ``show_figures``, or ``keep_figures`` is not a Boolean.
    ValueError
        If a count is below one, ``output_index`` is not an output of every benchmark, or a
        figure format is empty or unsupported. These checks run before the run folder is
        created, so an invalid request writes no file. A benchmark that returns an invalid
        output raises during the run.

    Notes
    -----
    A two-variable benchmark without a complete retained grid gets no surface; the run prints
    ``"<key>: no surface view; ..."``. The plot helpers return unmanaged figures.
    ``pyplot.figure(figure)`` adds each one to the pyplot figure list, so that ``pyplot.show()``
    can display it. The figures are shown only after the run folder closes: while it is open,
    it copies the console output of the whole process, so a waiting window must not hold it
    open. An error while the figures are drawn or saved closes them. Each saved image shows the
    whole figure.
    """
    # Matplotlib loads only when run() is called, so the statistics functions and the plot
    # helpers can be imported without its import time.
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import save_figure

    # Check every input first, so an invalid request raises before the run folder exists.
    for key in keys:
        BENCHMARK_REGISTRY[key]
    # Built-in integers from here on, so the JSON summary can record the options.
    (
        n_samples_1d,
        n_samples_2d,
        n_samples_high_d,
        batch_size,
        max_retained_points,
        output_index,
    ) = _check_counts(
        n_samples_1d=n_samples_1d,
        n_samples_2d=n_samples_2d,
        n_samples_high_d=n_samples_high_d,
        batch_size=batch_size,
        max_retained_points=max_retained_points,
        output_index=output_index,
    )
    for key in keys:
        _check_output_index(BENCHMARK_REGISTRY[key], key, output_index)
    formats = (figure_formats,) if isinstance(figure_formats, str) else tuple(figure_formats)
    if not formats or any(
        not isinstance(name, str) or choice_key(name) not in _FIGURE_FORMATS for name in formats
    ):
        raise ValueError(
            f"figure_formats must be nonempty formats of {sorted(_FIGURE_FORMATS)}; "
            f"received {formats!r}"
        )
    for name, value in (
        ("create_figures", create_figures),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool")

    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("visualize_benchmark_functions", results_folder=Path(results_folder))
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        results = print_benchmark_statistics_table(
            keys,
            n_samples_1d=n_samples_1d,
            n_samples_2d=n_samples_2d,
            n_samples_high_d=n_samples_high_d,
            batch_size=batch_size,
            max_retained_points=max_retained_points,
            output_index=output_index,
            rng=generator,
        )
        # Without a run folder and without a request to show or keep them, the figures are
        # not drawn.
        if create_figures and (run_folder is not None or show_figures or keep_figures):
            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when pyplot registers it: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    for statistics in results:
                        views = plot_benchmark(
                            statistics.benchmark_key, statistics=statistics, rng=generator
                        )
                        if statistics.retained_designs.shape[1] == 2 and "surface" not in views:
                            print(
                                f"{statistics.benchmark_key}: no surface view; the retained "
                                "rows do not form a complete grid with two levels per axis.",
                                flush=True,
                            )
                        for name, view in views.items():
                            figure = plt.figure(view)
                            figures.append(figure)
                            if run_folder is not None:
                                save_figure(
                                    figure,
                                    run_folder / f"{statistics.benchmark_key}_{name}",
                                    formats=formats,
                                )
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
        if run_folder is not None:
            _save_summaries(
                run_folder,
                results,
                {
                    "keys": list(keys),
                    "n_samples_1d": n_samples_1d,
                    "n_samples_2d": n_samples_2d,
                    "n_samples_high_d": n_samples_high_d,
                    "batch_size": batch_size,
                    "max_retained_points": max_retained_points,
                    "output_index": output_index,
                    "rng_seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                    "figure_formats": list(formats),
                },
            )
    if show_figures and figures:
        # A blocking show returns when the user closes the windows.
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print benchmark statistics, record the run below RESULTS in the current folder, "
            "and show the views of each benchmark."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the reduced configuration of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    settings: BenchmarkVisualizationSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
